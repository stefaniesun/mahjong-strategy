"""Generate compact `.npz` supervised-learning shards for `TileSeqNet` (`encoder.v7`).

Runs Tier-1 teacher policies (`v7_winchoice_det`, `v9_flush_push_cal_det`, etc.) in
Python `Game` synced 1:1 in lockstep with `mahjong_rust.RustGame`, recording exact
native `encode_v7` tensors at every non-trivial decision point along with the game's
zero-sum final score for value-head warm-start.

Usage:
    # 30-second smoke test (200 games)
    python tools/generate_v7_sl_data.py --games 200 --shard-games 100 --workers 4 --out outputs/v7_sl_smoke

    # Production SL dataset (30,000 games ~ 4.5M decisions, resumable)
    python tools/generate_v7_sl_data.py --games 30000 --shard-games 500 --workers 8 --resume --out outputs/v7_sl_data_30k
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant.own_hand import fast_shanten_hand, fast_useful_indices
from assistant.recorder import PublicRecorder
from decision_core.build import build_decision_snapshot
from decision_core.types import PublicEvent
from decision_strategy import recommend as ds_recommend
from engine.config import RuleConfig, active_rule_config
from engine.fan_calc import WinContext, calculate_fan
from engine.game import Game
from engine.hand import Hand
from engine.tiles import SUITS, Tile, full_wall
from learning.models.tile_seq_net import (
    V7_ACTION_SIZE,
    V7_GLOBAL_DIM,
    V7_NUM_TILES,
    V7_SEQ_LEN,
    V7_SEQ_META_DIM,
    V7_TILE_DIM,
    V8_GLOBAL_DIM,
    V8_SEQ_LEN,
    V8_SEQ_META_DIM,
    V8_TILE_DIM,
    V9_GLOBAL_DIM,
    V9_OPP_DIM,
    V9_SEQ_LEN,
    V9_SEQ_META_DIM,
    V9_TILE_DIM,
)
from play.session import action_to_dict, next_actor
from policies.decision_boundary import choose_policy_action
from policies.tile_seq_policy import encode_v9_from_game, engine_action_to_index
from state.action_space import action_to_index

_WORKER_TEACHERS: dict[str, object] = {}
_WORKER_CFG = None
_CACHE_MODULES = ("assistant.winner_inference", "assistant.swap_v2", "assistant.swap_v1")
_PERSONA_FIXED_ID: dict[str, int] = {
    "human_flush": 101,
    "human_qidu": 202,
    "human_greed": 303,
    "human_pong": 404,
}


def _file_sha256(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _base_rule_dict(cfg: RuleConfig) -> dict:
    return {
        "base_score": int(cfg.base_score),
        "max_fan": int(cfg.max_fan),
        "self_draw_mode": str(cfg.self_draw_mode),
        "enable_heavenly_hand": bool(cfg.enable_heavenly_hand),
        "enable_earthly_hand": bool(cfg.enable_earthly_hand),
        "enable_eighteen_arhats": bool(cfg.enable_eighteen_arhats),
        "ming_gang_each": int(cfg.ming_gang_each),
        "buji_gang_each": int(cfg.buji_gang_each),
    }


def _verify_resumed_shard(
    shard_path: Path,
    manifest_entry: dict,
    *,
    expected_shard_idx: int,
    expected_seed_start: int,
    expected_games: int,
    expected_encoder_version: str,
    expected_rule_mix: str,
    expected_base_rule: dict,
    expected_teachers: list[str],
    expected_record_teachers: list[str],
    expected_teacher_ckpt_sha: str | None,
    expected_record_all_aux: bool,
    expected_with_oracle: bool,
    expected_with_gen4_oracle: bool,
    expected_keep_forced: bool,
    expected_with_gen6_oracle: bool = False,
    allow_teacher_switch: bool = False,
) -> dict:
    """Strictly verify a resumed shard's on-disk integrity, teacher weight SHA-256, and generation config."""
    if not shard_path.is_file():
        raise ValueError(f"Resume error: missing shard file {shard_path}")
    try:
        with np.load(shard_path) as data:
            actual_samples = int(len(data["action_idx"]))
            npz_meta = None
            if "meta_json" in data.files:
                npz_meta = json.loads(str(data["meta_json"].item()))
    except Exception as exc:
        raise ValueError(f"Resume error: corrupted or unreadable shard {shard_path.name}: {exc}") from exc

    exp_samples = int(manifest_entry.get("samples", -1))
    if actual_samples != exp_samples:
        raise ValueError(
            f"Resume error: {shard_path.name} sample count mismatch (npz={actual_samples} != manifest={exp_samples})"
        )

    man_prov = manifest_entry.get("provenance")
    if npz_meta is not None and isinstance(man_prov, dict) and npz_meta != man_prov:
        raise ValueError(f"Resume error: {shard_path.name} embedded meta_json disagrees with manifest provenance")
    prov = npz_meta if isinstance(npz_meta, dict) else (man_prov if isinstance(man_prov, dict) else None)
    if prov is None:
        raise ValueError(
            f"Resume error: {shard_path.name} lacks per-shard provenance (teacher_ckpt_sha256 / config). "
            "Use a clean --out directory instead of resuming an unverified legacy dataset."
        )

    strict_checks = [
        ("shard_idx", prov.get("shard_idx"), expected_shard_idx),
        ("seed_start", prov.get("seed_start"), expected_seed_start),
        ("games", prov.get("games"), expected_games),
        ("encoder_version", prov.get("encoder_version"), expected_encoder_version),
        ("rule_mix", prov.get("rule_mix"), expected_rule_mix),
        ("base_rule_config", prov.get("base_rule_config"), expected_base_rule),
        ("teacher_ckpt_sha256", prov.get("teacher_ckpt_sha256"), expected_teacher_ckpt_sha),
        ("record_all_aux", bool(prov.get("record_all_aux")), bool(expected_record_all_aux)),
        ("with_oracle", bool(prov.get("with_oracle")), bool(expected_with_oracle)),
        ("with_gen4_oracle", bool(prov.get("with_gen4_oracle")), bool(expected_with_gen4_oracle)),
        ("with_gen6_oracle", bool(prov.get("with_gen6_oracle", False)), bool(expected_with_gen6_oracle)),
        ("keep_forced", bool(prov.get("keep_forced")), bool(expected_keep_forced)),
    ]
    if not allow_teacher_switch:
        strict_checks.append(("teachers", prov.get("teachers"), list(expected_teachers)))
        strict_checks.append(("record_teachers", prov.get("record_teachers"), list(expected_record_teachers)))

    mismatches = [f"{k}: shard={got!r} != current={exp!r}" for k, got, exp in strict_checks if got != exp]
    if mismatches:
        raise ValueError(
            f"Resume config/weight mismatch on {shard_path.name}: {'; '.join(mismatches)}"
        )
    return prov


def _release_caches() -> None:
    for name in _CACHE_MODULES:
        mod = sys.modules.get(name)
        if mod is None:
            continue
        for val in list(vars(mod).values()):
            clear = getattr(val, "cache_clear", None)
            if callable(clear):
                try:
                    clear()
                except Exception:
                    pass
    try:
        from assistant.zoo import clear_all_zoo_caches

        clear_all_zoo_caches()
    except Exception:
        pass


def _public_events(events: list[dict], kong_income: dict | None = None) -> list[PublicEvent]:
    out: list[PublicEvent] = []
    for seq, event in enumerate(events):
        kind = event["type"]
        mode = ("tsumogiri" if event["tsumogiri"] else "tedashi") if kind == "discard" else None
        out.append(
            PublicEvent(
                kind={"self_win": "self_draw", "rob_kong_win": "rob_kong"}.get(kind, kind),
                player_id=event["seat"],
                sequence=seq,
                mode=mode,
                from_player=event.get("from"),
                tile=event.get("tile"),
                kong_kind=event.get("kong_kind"),
                kong_income=(kong_income or {}).get((event["seat"], event.get("tile"))) if kind == "kong" else None,
            )
        )
    return out


class _TeacherV1Policy:
    """Phase-1 verified Teacher v1 (`decision_core` + `decision_strategy.recommend`)."""

    def choose_from_game(self, state, recorder, actor: int, legal_actions):
        if len(legal_actions) == 1:
            return legal_actions[0]
        by_id = {}
        uniq = []
        for a in legal_actions:
            aid = action_to_index(action_to_dict(a))
            if aid not in by_id:
                by_id[aid] = a
                uniq.append(a)
        snap = build_decision_snapshot(
            state,
            actor,
            legal_actions=uniq,
            public_events=_public_events(recorder.events, recorder.kong_income),
        )
        strat = ds_recommend(snap)
        return by_id[strat["recommended_action_ids"][0]]


def extract_oracle_labels(
    state,
    actor: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract 100% exact engine ground-truth labels strictly for SL auxiliary heads.

    Never fed into model inputs. Returns:
    - `oracle_dealin`     [27]    uint8 (0/1: discarding tile t deals in to >=1 active opponent)
    - `oracle_tile_loc`   [27, 4] uint8 (true unseen counts in wall / next / across / previous)
    - `oracle_opp_tenpai` [3]     uint8 (0/1: relative opponent 1..3 is currently tenpai)
    - `oracle_opp_pure`   [3, 3]  uint8 (0/1: relative opponent 1..3 is pure W/T/B)
    - `oracle_opp_active` [3]     uint8 (0/1: relative opponent 1..3 is active / non-won in play)
    """
    dealin = np.zeros((V7_NUM_TILES,), dtype=np.uint8)
    tile_loc = np.zeros((V7_NUM_TILES, 4), dtype=np.uint8)
    opp_tenpai = np.zeros((3,), dtype=np.uint8)
    opp_pure = np.zeros((3, 3), dtype=np.uint8)
    opp_active = np.zeros((3,), dtype=np.uint8)

    if state.phase != "play":
        return dealin, tile_loc, opp_tenpai, opp_pure, opp_active

    for wt in state.wall:
        tile_loc[wt.index, 0] += 1

    for rel_idx, offset in enumerate((1, 2, 3)):
        opp = (actor + offset) % 4
        h = state.hands[opp]
        for ti in range(V7_NUM_TILES):
            c = h.counts[ti]
            if c > 0:
                tile_loc[ti, offset] = c
        if state.won[opp]:
            continue
        opp_active[rel_idx] = 1

        # Exact pure-suit ground truth (all concealed + melds belong to a single suit)
        suits_present: set[int] = set()
        for s_idx in range(3):
            base = s_idx * 9
            if any(h.counts[base + r] > 0 for r in range(9)):
                suits_present.add(s_idx)
        for m in h.melds:
            if m.tiles:
                suits_present.add(SUITS.index(m.tiles[0].suit))
        if len(suits_present) == 1:
            only_s = next(iter(suits_present))
            opp_pure[rel_idx, only_s] = 1

        # Exact tenpai & wait tiles (requires 0 void-suit tiles in hand)
        void_suit = state.void_suits[opp]
        void_idx = SUITS.index(void_suit) if void_suit is not None else None
        has_void = void_idx is not None and any(h.counts[void_idx * 9 + r] > 0 for r in range(9))
        if not has_void and sum(h.counts) % 3 == 1:
            if fast_shanten_hand(h.counts, len(h.melds), void_idx) == 0:
                waits = fast_useful_indices(h.counts, len(h.melds), void_idx, 0)
                if waits:
                    opp_tenpai[rel_idx] = 1
                    for wi in waits:
                        dealin[wi] = 1

    return dealin, tile_loc, opp_tenpai, opp_pure, opp_active


def extract_qidu_oracle_labels(state, actor: int) -> np.ndarray:
    """Extract exact Seven-Pairs (`>=5` pair-slots, 0 melds, 0 void tiles) ground-truth `[3]` uint8."""
    opp_qidu = np.zeros((3,), dtype=np.uint8)
    if state.phase != "play":
        return opp_qidu
    for rel_idx, offset in enumerate((1, 2, 3)):
        opp = (actor + offset) % 4
        if state.won[opp]:
            continue
        h = state.hands[opp]
        if len(h.melds) > 0:
            continue
        void_suit = state.void_suits[opp]
        void_idx = SUITS.index(void_suit) if void_suit is not None else None
        if void_idx is not None and any(h.counts[void_idx * 9 + r] > 0 for r in range(9)):
            continue
        pair_slots = sum(int(c) // 2 for c in h.counts)
        if pair_slots >= 5:
            opp_qidu[rel_idx] = 1
    return opp_qidu


def extract_gen4_oracle_labels(
    state,
    actor: int,
    cfg=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract Gen4 exact ground-truth tactical risk labels strictly for SL auxiliary heads.

    Never fed into model inputs. Returns:
    - `oracle_pong_trap`  [27] uint8 (0/1: discarding t lets >=1 active UNREADY opp pong t directly into tenpai)
    - `oracle_big_dealin` [27] uint8 (0/1: discarding t deals into >=1 active tenpai opp with >=2 fan payout)
    """
    pong_trap = np.zeros((V7_NUM_TILES,), dtype=np.uint8)
    big_dealin = np.zeros((V7_NUM_TILES,), dtype=np.uint8)
    if state.phase != "play":
        return pong_trap, big_dealin
    rule_cfg = cfg if cfg is not None else active_rule_config()

    for offset in (1, 2, 3):
        opp = (actor + offset) % 4
        if state.won[opp]:
            continue
        h = state.hands[opp]
        void_suit = state.void_suits[opp]
        void_idx = SUITS.index(void_suit) if void_suit is not None else None
        has_void = void_idx is not None and any(h.counts[void_idx * 9 + r] > 0 for r in range(9))
        n_melds = len(h.melds)

        is_tenpai = False
        waits: list[int] = []
        if not has_void and sum(h.counts) % 3 == 1:
            if fast_shanten_hand(h.counts, n_melds, void_idx) == 0:
                waits = list(fast_useful_indices(h.counts, n_melds, void_idx, 0))
                if waits:
                    is_tenpai = True

        if is_tenpai:
            for wi in waits:
                trial = Hand(counts=list(h.counts), melds=list(h.melds))
                trial.add(Tile.from_index(wi))
                if calculate_fan(trial, WinContext(), rule_cfg).fan >= 2:
                    big_dealin[wi] = 1
        elif sum(h.counts) >= 4:
            # Unready opponent: check which tiles t they can pong AND immediately discard into tenpai
            c_work = list(h.counts)
            for ti in range(V7_NUM_TILES):
                if c_work[ti] < 2:
                    continue
                if void_idx is not None and (ti // 9) == void_idx:
                    continue
                c_work[ti] -= 2
                # Fast void-count precheck: after pong, discarding 1 tile can clear at most 1 remaining void tile
                v_rem = sum(c_work[void_idx * 9 + r] for r in range(9)) if void_idx is not None else 0
                if v_rem <= 1:
                    found = False
                    for di in range(V7_NUM_TILES):
                        if c_work[di] <= 0:
                            continue
                        if v_rem == 1 and (void_idx is None or (di // 9) != void_idx):
                            continue
                        c_work[di] -= 1
                        if fast_shanten_hand(c_work, n_melds + 1, void_idx) == 0:
                            if fast_useful_indices(c_work, n_melds + 1, void_idx, 0):
                                found = True
                        c_work[di] += 1
                        if found:
                            pong_trap[ti] = 1
                            break
                c_work[ti] += 2

    return pong_trap, big_dealin


def extract_gen6_oracle_labels(
    state,
    actor: int,
    cfg=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract Gen6 dense per-opponent Oracle ground truth strictly for SL auxiliary heads.

    Never fed into model inputs. Returns:
    - `opp_hand_counts` [3, 27] uint8 (0..4 concealed tile counts for relative opp 1..3)
    - `opp_dealin`      [3, 27] uint8 (0/1: discarding tile t deals into relative opp r)
    - `opp_pong_trap`   [3, 27] uint8 (0/1: discarding tile t lets unready opp r pong into tenpai)
    - `opp_shanten`     [3]     uint8 (0..3: min(3, exact shanten incl. remaining void tiles))
    - `opp_fan`         [3]     uint8 (0..3: min(3, max wait fan) when tenpai, else 0)
    """
    opp_hand = np.zeros((3, V7_NUM_TILES), dtype=np.uint8)
    opp_dealin = np.zeros((3, V7_NUM_TILES), dtype=np.uint8)
    opp_pong_trap = np.zeros((3, V7_NUM_TILES), dtype=np.uint8)
    opp_shanten = np.full((3,), 3, dtype=np.uint8)
    opp_fan = np.zeros((3,), dtype=np.uint8)

    if state.phase != "play":
        return opp_hand, opp_dealin, opp_pong_trap, opp_shanten, opp_fan
    rule_cfg = cfg if cfg is not None else active_rule_config()

    for rel_idx, offset in enumerate((1, 2, 3)):
        opp = (actor + offset) % 4
        if state.won[opp]:
            continue
        h = state.hands[opp]
        for ti in range(V7_NUM_TILES):
            c = int(h.counts[ti])
            if c > 0:
                opp_hand[rel_idx, ti] = min(4, c)

        void_suit = state.void_suits[opp]
        void_idx = SUITS.index(void_suit) if void_suit is not None else None
        void_cnt = sum(int(h.counts[void_idx * 9 + r]) for r in range(9)) if void_idx is not None else 0
        n_melds = len(h.melds)

        sh = fast_shanten_hand(h.counts, n_melds, void_idx)
        eff_sh = max(int(sh), int(void_cnt))
        opp_shanten[rel_idx] = min(3, max(0, eff_sh))

        is_tenpai = False
        if void_cnt == 0 and sum(h.counts) % 3 == 1 and sh == 0:
            waits = list(fast_useful_indices(h.counts, n_melds, void_idx, 0))
            if waits:
                is_tenpai = True
                opp_shanten[rel_idx] = 0
                max_f = 0
                for wi in waits:
                    opp_dealin[rel_idx, wi] = 1
                    trial = Hand(counts=list(h.counts), melds=list(h.melds))
                    trial.add(Tile.from_index(wi))
                    f_val = int(calculate_fan(trial, WinContext(), rule_cfg).fan)
                    if f_val > max_f:
                        max_f = f_val
                opp_fan[rel_idx] = min(3, max_f)
        if not is_tenpai and sum(h.counts) >= 4:
            c_work = list(h.counts)
            for ti in range(V7_NUM_TILES):
                if c_work[ti] < 2:
                    continue
                if void_idx is not None and (ti // 9) == void_idx:
                    continue
                c_work[ti] -= 2
                v_rem = sum(c_work[void_idx * 9 + r] for r in range(9)) if void_idx is not None else 0
                if v_rem <= 1:
                    found = False
                    for di in range(V7_NUM_TILES):
                        if c_work[di] <= 0:
                            continue
                        if v_rem == 1 and (void_idx is None or (di // 9) != void_idx):
                            continue
                        c_work[di] -= 1
                        if fast_shanten_hand(c_work, n_melds + 1, void_idx) == 0:
                            if fast_useful_indices(c_work, n_melds + 1, void_idx, 0):
                                found = True
                        c_work[di] += 1
                        if found:
                            opp_pong_trap[rel_idx, ti] = 1
                            break
                c_work[ti] += 2

    return opp_hand, opp_dealin, opp_pong_trap, opp_shanten, opp_fan


def extract_gen6_oracle_labels(
    state,
    actor: int,
    cfg=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract Gen6 dense per-opponent Oracle ground truth strictly for SL auxiliary heads.

    Never fed into model inputs. Returns:
    - `opp_hand_counts` [3, 27] uint8 (0..4 concealed tile counts for relative opp 1..3)
    - `opp_dealin`      [3, 27] uint8 (0/1: discarding tile t deals into relative opp r)
    - `opp_pong_trap`   [3, 27] uint8 (0/1: discarding tile t lets unready opp r pong into tenpai)
    - `opp_shanten`     [3]     uint8 (0..3: min(3, exact shanten incl. remaining void tiles))
    - `opp_fan`         [3]     uint8 (0..3: min(3, max wait fan) when tenpai, else 0)
    """
    opp_hand = np.zeros((3, V7_NUM_TILES), dtype=np.uint8)
    opp_dealin = np.zeros((3, V7_NUM_TILES), dtype=np.uint8)
    opp_pong_trap = np.zeros((3, V7_NUM_TILES), dtype=np.uint8)
    opp_shanten = np.full((3,), 3, dtype=np.uint8)
    opp_fan = np.zeros((3,), dtype=np.uint8)

    if state.phase != "play":
        return opp_hand, opp_dealin, opp_pong_trap, opp_shanten, opp_fan
    rule_cfg = cfg if cfg is not None else active_rule_config()

    for rel_idx, offset in enumerate((1, 2, 3)):
        opp = (actor + offset) % 4
        if state.won[opp]:
            continue
        h = state.hands[opp]
        for ti in range(V7_NUM_TILES):
            c = int(h.counts[ti])
            if c > 0:
                opp_hand[rel_idx, ti] = min(4, c)

        void_suit = state.void_suits[opp]
        void_idx = SUITS.index(void_suit) if void_suit is not None else None
        void_cnt = sum(int(h.counts[void_idx * 9 + r]) for r in range(9)) if void_idx is not None else 0
        n_melds = len(h.melds)

        sh = fast_shanten_hand(h.counts, n_melds, void_idx)
        eff_sh = max(int(sh), int(void_cnt))
        opp_shanten[rel_idx] = min(3, max(0, eff_sh))

        is_tenpai = False
        if void_cnt == 0 and sum(h.counts) % 3 == 1 and sh == 0:
            waits = list(fast_useful_indices(h.counts, n_melds, void_idx, 0))
            if waits:
                is_tenpai = True
                opp_shanten[rel_idx] = 0
                max_f = 0
                for wi in waits:
                    opp_dealin[rel_idx, wi] = 1
                    trial = Hand(counts=list(h.counts), melds=list(h.melds))
                    trial.add(Tile.from_index(wi))
                    f_val = int(calculate_fan(trial, WinContext(), rule_cfg).fan)
                    if f_val > max_f:
                        max_f = f_val
                opp_fan[rel_idx] = min(3, max_f)
        if not is_tenpai and sum(h.counts) >= 4:
            c_work = list(h.counts)
            for ti in range(V7_NUM_TILES):
                if c_work[ti] < 2:
                    continue
                if void_idx is not None and (ti // 9) == void_idx:
                    continue
                c_work[ti] -= 2
                v_rem = sum(c_work[void_idx * 9 + r] for r in range(9)) if void_idx is not None else 0
                if v_rem <= 1:
                    found = False
                    for di in range(V7_NUM_TILES):
                        if c_work[di] <= 0:
                            continue
                        if v_rem == 1 and (void_idx is None or (di // 9) != void_idx):
                            continue
                        c_work[di] -= 1
                        if fast_shanten_hand(c_work, n_melds + 1, void_idx) == 0:
                            if fast_useful_indices(c_work, n_melds + 1, void_idx, 0):
                                found = True
                        c_work[di] += 1
                        if found:
                            opp_pong_trap[rel_idx, ti] = 1
                            break
                c_work[ti] += 2

    return opp_hand, opp_dealin, opp_pong_trap, opp_shanten, opp_fan


def _init_worker(teacher_names: list[str], teacher_ckpt_str: str = "") -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    global _WORKER_TEACHERS, _WORKER_CFG
    _WORKER_CFG = active_rule_config()
    _WORKER_TEACHERS = {}

    from assistant.bot import AssistantPolicy
    from assistant.zoo import load_version, parse_zoo_spec
    from play.ai import DEFAULT_V7_PPO
    from policies.human_archetypes import HumanArchetypePolicy
    from policies.rule_policy import RulePolicy
    from policies.rule_policy_plus import PlusConfig, RulePlusPolicy
    from policies.tile_seq_policy import TileSeqPolicy

    pinned_ckpt = Path(teacher_ckpt_str) if teacher_ckpt_str else DEFAULT_V7_PPO

    if any(
        n in ("v7_ppo", "exact_v7_ppo", "v7_ppo_rand", "gen1_ppo", "human_flush", "human_qidu", "human_greed", "human_pong")
        or n.startswith("v7_ppo:")
        for n in teacher_names
    ):
        import torch

        torch.set_num_threads(1)

    shared_base_v7: TileSeqPolicy | None = None

    def _get_shared_v7() -> TileSeqPolicy:
        nonlocal shared_base_v7
        if shared_base_v7 is None:
            shared_base_v7 = TileSeqPolicy(pinned_ckpt, device="cpu", stochastic=False)
        return shared_base_v7

    for name in set(teacher_names):
        if name == "teacher_v1":
            _WORKER_TEACHERS[name] = _TeacherV1Policy()
        elif name == "v7_ppo":
            _WORKER_TEACHERS[name] = _get_shared_v7()
        elif name == "exact_v7_ppo":
            from policies.exact_endgame_arbiter import ExactEndgameNeuralPolicy

            _WORKER_TEACHERS[name] = ExactEndgameNeuralPolicy(pinned_ckpt, device="cpu")
        elif name == "v7_ppo_rand":
            _WORKER_TEACHERS[name] = TileSeqPolicy(pinned_ckpt, device="cpu", stochastic=True, temperature=0.45)
        elif name in _PERSONA_FIXED_ID:
            _WORKER_TEACHERS[name] = HumanArchetypePolicy(
                name, base_policy=_get_shared_v7(), seed=_PERSONA_FIXED_ID[name]
            )
        elif name == "gen1_ppo":
            gen1_p = ROOT / "training_artifacts" / "v7_rust_run1" / "best_v7_ppo_v020_500upd.pt"
            _WORKER_TEACHERS[name] = TileSeqPolicy(gen1_p, device="cpu", stochastic=False)
        elif name.startswith("v7_ppo:"):
            ckpt_p = Path(name.split(":", 1)[1])
            _WORKER_TEACHERS[name] = TileSeqPolicy(ckpt_p, device="cpu", stochastic=False)
        elif name == "s3_rule":
            _WORKER_TEACHERS[name] = RulePolicy()
        elif name == "s3_plus":
            _WORKER_TEACHERS[name] = RulePlusPolicy(PlusConfig.parse("all"))
        elif name == "assistant_det":
            _WORKER_TEACHERS[name] = AssistantPolicy(stochastic=False, exact_swap_live=False)
        elif name == "assistant_rand":
            _WORKER_TEACHERS[name] = AssistantPolicy(stochastic=True, exact_swap_live=False)
        else:
            parsed = parse_zoo_spec(name)
            if parsed is None:
                raise ValueError(f"Unknown teacher policy: {name}")
            ver, stoch = parsed
            _WORKER_TEACHERS[name] = load_version(ver, stochastic=stoch, exact_swap_live=False)


def _phase_id(rs_game) -> int:
    ph = rs_game.phase
    if ph == "swap_three":
        return 0
    if ph == "declare_void":
        return 1
    # Distinguish play-discard vs play-response via legal_mask (0..26 are discards)
    return 2


def _parse_rule_mix(spec: str, base_cfg: RuleConfig) -> list[tuple[RuleConfig, float]]:
    """Parse `--rule-mix` like '3:add_di:0.70,4:add_di:0.20,3:add_fan:0.10'."""
    if not spec.strip():
        return [(base_cfg, 1.0)]
    items: list[tuple[RuleConfig, float]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        toks = part.split(":")
        if len(toks) != 3:
            raise ValueError(f"Invalid --rule-mix entry {part!r}; expected 'max_fan:self_draw_mode:weight'")
        mf = int(toks[0])
        sdm = toks[1].strip()
        w = float(toks[2])
        if w <= 0.0:
            continue
        items.append(
            (
                RuleConfig(
                    base_score=base_cfg.base_score,
                    ming_gang_each=base_cfg.ming_gang_each,
                    buji_gang_each=base_cfg.buji_gang_each,
                    max_fan=mf,
                    self_draw_mode=sdm,
                ),
                w,
            )
        )
    if not items:
        return [(base_cfg, 1.0)]
    tot = sum(w for _, w in items)
    return [(c, w / tot) for c, w in items]


def _pick_rule_for_seed(rule_mix: list[tuple[RuleConfig, float]], seed: int) -> RuleConfig:
    if len(rule_mix) == 1:
        return rule_mix[0][0]
    u = random.Random(seed * 2654435761 + 17).random()
    acc = 0.0
    for c, w in rule_mix:
        acc += w
        if u <= acc:
            return c
    return rule_mix[-1][0]


def _next_opp_event_label(action_events: list[tuple], start_ev_idx: int, actor: int) -> int:
    """Return 0..26 (opp discard), 27..53 (opp pong/kong), 54 (opp win), or -1 if none."""
    for ev in action_events[start_ev_idx:]:
        ev_seat, ev_tile, ev_kind = int(ev[0]), int(ev[1]), int(ev[2])
        if ev_seat == actor:
            continue
        if ev_kind == 0 and 0 <= ev_tile < 27:
            return ev_tile
        if ev_kind in (1, 2, 3, 4) and 0 <= ev_tile < 27:
            return 27 + ev_tile
        if ev_kind in (5, 6):
            return 54
    return -1


def _generate_shard(args: tuple) -> dict:
    (
        shard_idx,
        seed_start,
        num_games,
        teacher_names,
        record_names,
        keep_forced,
        with_oracle,
        with_gen4_oracle,
        with_gen6_oracle,
        encoder_version,
        rule_mix_spec,
        record_all_aux,
        teacher_ckpt_str,
        teacher_ckpt_sha,
        out_dir_str,
    ) = args
    import mahjong_rust

    is_v9 = encoder_version == "v9"
    is_v8 = encoder_version == "v8"
    is_v8_plus = is_v8 or is_v9
    t_dim = V9_TILE_DIM if is_v9 else V8_TILE_DIM
    g_dim = V9_GLOBAL_DIM if is_v9 else (V8_GLOBAL_DIM if is_v8 else V7_GLOBAL_DIM)
    s_len = V9_SEQ_LEN if is_v9 else (V8_SEQ_LEN if is_v8 else V7_SEQ_LEN)
    s_meta = V9_SEQ_META_DIM if is_v9 else (V8_SEQ_META_DIM if is_v8 else V7_SEQ_META_DIM)

    record_set = set(record_names) if record_names else None
    record_sorted = sorted(record_set) if record_set else []

    out_dir = Path(out_dir_str)
    shard_path = out_dir / f"shard_{shard_idx:04d}.npz"
    tmp_path = out_dir / f"shard_{shard_idx:04d}.tmp.npz"
    base_cfg = _WORKER_CFG
    rule_mix = _parse_rule_mix(rule_mix_spec, base_cfg)

    t0 = time.time()
    rng = random.Random(seed_start * 10007 + shard_idx * 97 + 13)

    tile_list: list[np.ndarray] = []
    opp_list: list[np.ndarray] = []
    glob_list: list[np.ndarray] = []
    seq_t_list: list[np.ndarray] = []
    seq_m_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    act_list: list[int] = []
    raw_act_list: list[int] = []
    arb_override_list: list[int] = []
    arb_reason_list: list[int] = []
    enum_status_list: list[int] = []
    enum_ms_list: list[float] = []
    deal_seed_list: list[int] = []
    step_idx_list: list[int] = []
    score_list: list[float] = []
    phase_list: list[int] = []
    policy_mask_list: list[int] = []
    oracle_dealin_list: list[np.ndarray] = []
    oracle_loc_list: list[np.ndarray] = []
    oracle_tenpai_list: list[np.ndarray] = []
    oracle_pure_list: list[np.ndarray] = []
    oracle_active_list: list[np.ndarray] = []
    oracle_pong_trap_list: list[np.ndarray] = []
    oracle_big_dealin_list: list[np.ndarray] = []
    oracle_qidu_list: list[np.ndarray] = []
    oracle_next_opp_list: list[int] = []
    oracle_opp_hand_list: list[np.ndarray] = []
    oracle_opp_dealin_list: list[np.ndarray] = []
    oracle_opp_pong_trap_list: list[np.ndarray] = []
    oracle_opp_shanten_list: list[np.ndarray] = []
    oracle_opp_fan_list: list[np.ndarray] = []

    rs_cache: dict[tuple, object] = {}

    def _get_rs_game(gcfg: RuleConfig):
        key = (gcfg.base_score, gcfg.max_fan, gcfg.self_draw_mode, gcfg.ming_gang_each, gcfg.buji_gang_each)
        if key not in rs_cache:
            try:
                rs_cache[key] = mahjong_rust.RustGame(
                    base_score=gcfg.base_score,
                    max_fan=gcfg.max_fan,
                    self_draw_mode=gcfg.self_draw_mode,
                    ming_gang_each=gcfg.ming_gang_each,
                    buji_gang_each=gcfg.buji_gang_each,
                )
            except TypeError:
                rs_cache[key] = mahjong_rust.RustGame(
                    base_score=gcfg.base_score,
                    max_fan=gcfg.max_fan,
                    self_draw_mode=gcfg.self_draw_mode,
                )
        return rs_cache[key]

    total_steps = 0
    arb_enum_complete = 0
    arb_enum_limit = 0
    arb_enum_ms_vals: list[float] = []
    arb_reason_counts: dict[str, int] = {}
    arb_override_deals: set[int] = set()

    for g in range(num_games):
        seed = seed_start + g
        dealer = seed % 4
        cfg = _pick_rule_for_seed(rule_mix, seed)
        rs_game = _get_rs_game(cfg)
        # Per-game deterministic rng seeded strictly from `seed` (100% invariant to shard_games & worker count!)
        g_rng = random.Random(seed * 10007 + 13)
        lineup = [g_rng.choice(teacher_names) for _ in range(4)]
        if record_set and not any(t in record_set for t in lineup):
            lineup[g_rng.randrange(4)] = g_rng.choice(record_sorted)

        # Deterministic wall & dice shared between Python Game and RustGame
        py_rng_clone = random.Random(seed)
        raw_wall = full_wall()
        py_rng_clone.shuffle(raw_wall)
        raw_wall_indices = [t.index for t in raw_wall]
        dice = (py_rng_clone.randint(1, 6), py_rng_clone.randint(1, 6))

        py_game = Game(seed=seed, dealer=dealer, config=cfg)
        py_game.reset()
        rec = PublicRecorder(py_game)
        rs_game.reset_from_wall(raw_wall_indices, dealer, dice)

        game_sample_start = len(act_list)
        game_actors: list[int] = []
        game_ev_markers: list[tuple[int, int, int]] = []  # (actor, ev_len_before, phase_id)

        steps = 0
        while not py_game.state.finished and steps < 1000:
            actor = next_actor(py_game)
            if actor is None:
                break
            legal = py_game.legal_actions(actor)
            t_name = lineup[actor]
            pol = _WORKER_TEACHERS[t_name]
            # Per-(seed, step, actor, persona) deterministic RNG reset -> zero worker/PYTHONHASHSEED drift
            if hasattr(pol, "rng") and t_name in _PERSONA_FIXED_ID:
                pol.rng = random.Random(
                    seed * 131071 + steps * 257 + actor * 37 + _PERSONA_FIXED_ID[t_name]
                )
            if getattr(pol, "uses_rust_v7", False):
                act = pol.choose_from_rust(rs_game, actor, legal)
            elif hasattr(pol, "choose_from_game"):
                act = pol.choose_from_game(py_game.state, rec, actor, legal)
            else:
                act = choose_policy_action(py_game.state, actor, pol).action

            act_idx = engine_action_to_index(act)
            is_rec_teacher = (record_set is None or t_name in record_set)
            is_nontrivial = (keep_forced or len(legal) > 1)
            should_record = is_nontrivial and (is_rec_teacher or (record_all_aux and py_game.state.phase == "play"))

            diag = getattr(pol, "last_diag", None) if is_rec_teacher else None
            if diag is not None and is_nontrivial:
                if diag["enum_status_code"] == 1:
                    arb_enum_complete += 1
                elif diag["enum_status_code"] == 2:
                    arb_enum_limit += 1
                arb_enum_ms_vals.append(float(diag["enum_ms"]))
                if diag.get("overridden"):
                    rsn_str = str(diag.get("reason") or "unknown")
                    arb_reason_counts[rsn_str] = arb_reason_counts.get(rsn_str, 0) + 1
                    arb_override_deals.add(int(seed))

            if should_record:
                if is_v9:
                    if hasattr(rs_game, "encode_v9"):
                        tile_f, opp_f, glob_f, seq_t, seq_m, mask_b = rs_game.encode_v9(actor)
                    else:
                        tile_f, opp_f, glob_f, seq_t, seq_m, mask_b = encode_v9_from_game(
                            py_game.state, rec, actor, legal
                        )
                    opp_list.append(np.asarray(opp_f, dtype=np.float16).reshape(3, V9_OPP_DIM))
                elif is_v8:
                    tile_f, glob_f, seq_t, seq_m, mask_b = rs_game.encode_v8(actor)
                else:
                    tile_f, glob_f, seq_t, seq_m, mask_b = rs_game.encode_v7(actor)
                if not mask_b[act_idx]:
                    raise RuntimeError(
                        f"Lockstep legality mismatch at seed={seed} step={steps} actor={actor} act_idx={act_idx}"
                    )
                tile_list.append(np.asarray(tile_f, dtype=np.float16).reshape(V7_NUM_TILES, t_dim))
                glob_list.append(np.asarray(glob_f, dtype=np.float16))
                seq_t_list.append(np.asarray(seq_t, dtype=np.uint8))
                seq_m_list.append(np.asarray(seq_m, dtype=np.float16).reshape(s_len, s_meta))
                mask_list.append(np.asarray(mask_b, dtype=np.bool_))
                act_list.append(act_idx)
                raw_act_list.append(int(diag["raw_action_id"]) if diag is not None else act_idx)
                arb_override_list.append(1 if (diag is not None and diag.get("overridden")) else 0)
                arb_reason_list.append(int(diag["reason_id"]) if diag is not None else 0)
                enum_status_list.append(int(diag["enum_status_code"]) if diag is not None else 0)
                enum_ms_list.append(float(diag["enum_ms"]) if diag is not None else 0.0)
                deal_seed_list.append(int(seed))
                step_idx_list.append(int(steps))
                policy_mask_list.append(1 if is_rec_teacher else 0)
                game_actors.append(actor)

                # Phase tag for per-phase accuracy diagnostics
                if glob_f[0] > 0.5:
                    ph = 0  # swap_three
                elif glob_f[1] > 0.5:
                    ph = 1  # declare_void
                elif glob_f[2] > 0.5:
                    ph = 2  # play_discard / self-turn
                else:
                    ph = 3  # play_response / rob_kong
                phase_list.append(ph)
                game_ev_markers.append((actor, len(rec.action_events), ph))
                if with_oracle:
                    o_deal, o_loc, o_tp, o_pure, o_act = extract_oracle_labels(py_game.state, actor)
                    oracle_dealin_list.append(o_deal)
                    oracle_loc_list.append(o_loc)
                    oracle_tenpai_list.append(o_tp)
                    oracle_pure_list.append(o_pure)
                    oracle_active_list.append(o_act)
                    oracle_qidu_list.append(extract_qidu_oracle_labels(py_game.state, actor))
                    if with_gen4_oracle:
                        o_pt, o_bd = extract_gen4_oracle_labels(py_game.state, actor, cfg)
                        oracle_pong_trap_list.append(o_pt)
                        oracle_big_dealin_list.append(o_bd)
                    if with_gen6_oracle:
                        o_hc, o_od, o_opt, o_sh, o_fn = extract_gen6_oracle_labels(py_game.state, actor, cfg)
                        oracle_opp_hand_list.append(o_hc)
                        oracle_opp_dealin_list.append(o_od)
                        oracle_opp_pong_trap_list.append(o_opt)
                        oracle_opp_shanten_list.append(o_sh)
                        oracle_opp_fan_list.append(o_fn)

            rec.step(actor, act)
            rs_game.step_index(actor, act_idx)
            steps += 1
            total_steps += 1

        final_scores = py_game.state.scores
        for a in game_actors:
            score_list.append(float(final_scores[a]))
        if is_v8_plus and with_oracle:
            for a, ev_pos, ph in game_ev_markers:
                if ph >= 2:
                    oracle_next_opp_list.append(_next_opp_event_label(rec.action_events, ev_pos, a))
                else:
                    oracle_next_opp_list.append(-1)
        assert len(score_list) == len(act_list) and len(score_list) - game_sample_start == len(game_actors)

    n = len(act_list)
    arrays: dict[str, np.ndarray] = {
        "tile_obs": np.stack(tile_list, axis=0) if n else np.zeros((0, V7_NUM_TILES, t_dim), dtype=np.float16),
        "global_obs": np.stack(glob_list, axis=0) if n else np.zeros((0, g_dim), dtype=np.float16),
        "seq_tiles": np.stack(seq_t_list, axis=0) if n else np.zeros((0, s_len), dtype=np.uint8),
        "seq_meta": np.stack(seq_m_list, axis=0) if n else np.zeros((0, s_len, s_meta), dtype=np.float16),
        "legal_mask": np.stack(mask_list, axis=0) if n else np.zeros((0, V7_ACTION_SIZE), dtype=np.bool_),
        "action_idx": np.asarray(act_list, dtype=np.int16),
        "raw_action_idx": np.asarray(raw_act_list, dtype=np.int16),
        "arbiter_override": np.asarray(arb_override_list, dtype=np.uint8),
        "arbiter_reason_id": np.asarray(arb_reason_list, dtype=np.uint8),
        "endgame_enum_status": np.asarray(enum_status_list, dtype=np.uint8),
        "endgame_enum_ms": np.asarray(enum_ms_list, dtype=np.float16),
        "deal_seed": np.asarray(deal_seed_list, dtype=np.int32),
        "step_idx": np.asarray(step_idx_list, dtype=np.uint16),
        "final_score": np.asarray(score_list, dtype=np.float32),
        "phase_id": np.asarray(phase_list, dtype=np.uint8),
    }
    if is_v9:
        arrays["opp_obs"] = np.stack(opp_list, axis=0) if n else np.zeros((0, 3, V9_OPP_DIM), dtype=np.float16)
    if record_all_aux:
        arrays["policy_mask"] = np.asarray(policy_mask_list, dtype=np.uint8)
    if with_oracle:
        arrays["oracle_dealin"] = np.stack(oracle_dealin_list, axis=0) if n else np.zeros((0, V7_NUM_TILES), dtype=np.uint8)
        arrays["oracle_tile_loc"] = np.stack(oracle_loc_list, axis=0) if n else np.zeros((0, V7_NUM_TILES, 4), dtype=np.uint8)
        arrays["oracle_opp_tenpai"] = np.stack(oracle_tenpai_list, axis=0) if n else np.zeros((0, 3), dtype=np.uint8)
        arrays["oracle_opp_pure"] = np.stack(oracle_pure_list, axis=0) if n else np.zeros((0, 3, 3), dtype=np.uint8)
        arrays["oracle_opp_active"] = np.stack(oracle_active_list, axis=0) if n else np.zeros((0, 3), dtype=np.uint8)
        arrays["oracle_opp_qidu"] = np.stack(oracle_qidu_list, axis=0) if n else np.zeros((0, 3), dtype=np.uint8)
        if with_gen4_oracle:
            arrays["oracle_pong_trap"] = np.stack(oracle_pong_trap_list, axis=0) if n else np.zeros((0, V7_NUM_TILES), dtype=np.uint8)
            arrays["oracle_big_dealin"] = np.stack(oracle_big_dealin_list, axis=0) if n else np.zeros((0, V7_NUM_TILES), dtype=np.uint8)
        if is_v8_plus:
            arrays["oracle_next_opp_act"] = np.asarray(oracle_next_opp_list, dtype=np.int16)
        if with_gen6_oracle:
            arrays["oracle_opp_hand_counts"] = np.stack(oracle_opp_hand_list, axis=0) if n else np.zeros((0, 3, V7_NUM_TILES), dtype=np.uint8)
            arrays["oracle_opp_dealin"] = np.stack(oracle_opp_dealin_list, axis=0) if n else np.zeros((0, 3, V7_NUM_TILES), dtype=np.uint8)
            arrays["oracle_opp_pong_trap"] = np.stack(oracle_opp_pong_trap_list, axis=0) if n else np.zeros((0, 3, V7_NUM_TILES), dtype=np.uint8)
            arrays["oracle_opp_shanten"] = np.stack(oracle_opp_shanten_list, axis=0) if n else np.zeros((0, 3), dtype=np.uint8)
            arrays["oracle_opp_fan"] = np.stack(oracle_opp_fan_list, axis=0) if n else np.zeros((0, 3), dtype=np.uint8)
    shard_provenance = {
        "shard_idx": int(shard_idx),
        "seed_start": int(seed_start),
        "games": int(num_games),
        "encoder_version": f"rust.encoder.{encoder_version}",
        "rule_mix": rule_mix_spec or "default",
        "base_rule_config": _base_rule_dict(base_cfg),
        "teachers": list(teacher_names),
        "record_teachers": list(record_names or teacher_names),
        "teacher_ckpt": str(teacher_ckpt_str),
        "teacher_ckpt_sha256": teacher_ckpt_sha,
        "record_all_aux": bool(record_all_aux),
        "with_oracle": bool(with_oracle),
        "with_gen4_oracle": bool(with_gen4_oracle),
        "with_gen6_oracle": bool(with_gen6_oracle),
        "keep_forced": bool(keep_forced),
    }
    arrays["meta_json"] = np.asarray(json.dumps(shard_provenance, sort_keys=True, ensure_ascii=False))
    np.savez_compressed(tmp_path, **arrays)
    os.replace(tmp_path, shard_path)
    _release_caches()

    elapsed = time.time() - t0
    size_mb = shard_path.stat().st_size / (1024 * 1024)
    teacher_samples = int(sum(policy_mask_list))
    return {
        "shard_idx": shard_idx,
        "file": shard_path.name,
        "seed_start": seed_start,
        "games": num_games,
        "samples": n,
        "teacher_samples": teacher_samples,
        "steps": total_steps,
        "provenance": shard_provenance,
        "arbiter": {
            "enum_complete": arb_enum_complete,
            "enum_limit": arb_enum_limit,
            "overrides": int(sum(arb_override_list)),
            "unique_override_deals": len(arb_override_deals),
            "reasons": arb_reason_counts,
            "mean_enum_ms": round(float(np.mean(arb_enum_ms_vals)), 3) if arb_enum_ms_vals else 0.0,
        },
        "size_mb": round(size_mb, 2),
        "elapsed_sec": round(elapsed, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate compressed .npz SL shards for TileSeqNet (encoder.v7).")
    parser.add_argument("--games", type=int, default=30000, help="Total number of games to generate")
    parser.add_argument("--shard-games", type=int, default=500, help="Games per .npz shard")
    parser.add_argument("--seed-start", type=int, default=500_000, help="Starting game seed")
    parser.add_argument(
        "--teachers",
        type=str,
        default="teacher_v1",
        help="Comma-separated table policies (e.g. v7_ppo,v7_ppo,v7_ppo,teacher_v1)",
    )
    parser.add_argument(
        "--record-teachers",
        type=str,
        default="",
        help="Optional comma-separated subset of --teachers whose turns are recorded as SL targets (default: record all)",
    )
    parser.add_argument(
        "--teacher-ckpt",
        type=Path,
        default=None,
        help="Explicitly pin neural base checkpoint for v7_ppo / exact_v7_ppo / human_* teachers (prevents DEFAULT_V7_PPO drift)",
    )
    parser.add_argument(
        "--no-oracle",
        action="store_true",
        help="Disable saving the 4 Oracle auxiliary belief labels (dealin, tile_loc, opp_tenpai, opp_pure)",
    )
    parser.add_argument(
        "--with-gen4-oracle",
        action="store_true",
        help="Also save Gen4 Oracle risk labels (oracle_pong_trap, oracle_big_dealin) in shards",
    )
    parser.add_argument(
        "--with-gen6-oracle",
        action="store_true",
        help="Also save Gen6 dense per-opponent Oracle labels (81-cell hand counts, per-opp dealin/pong_trap/shanten/fan)",
    )
    parser.add_argument(
        "--encoder-version",
        type=str,
        default="v7",
        choices=("v7", "v8", "v9"),
        help="Observation schema: v7 (72x7), v8 (128x14 full-action), or v9 (Gen6 60-dim tiles + [3,28] opp_obs + 128x18)",
    )
    parser.add_argument(
        "--rule-mix",
        type=str,
        default="",
        help="Optional mixed room rules (e.g. '3:add_di:0.70,4:add_di:0.20,3:add_fan:0.10')",
    )
    parser.add_argument(
        "--record-all-aux",
        action="store_true",
        help="Record opponent seats' play steps with policy_mask=0 to supervise auxiliary heads on 100%% of turns",
    )
    parser.add_argument(
        "--keep-forced",
        action="store_true",
        help="Also record trivial single-legal-action steps (default: skip them)",
    )
    parser.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 4) - 1))
    parser.add_argument("--resume", action="store_true", help="Skip shards already completed in manifest (with per-shard weight/config verification)")
    parser.add_argument(
        "--allow-teacher-switch",
        action="store_true",
        help="When --resume is set, allow existing verified shards to have different --teachers/--record-teachers (still strictly enforces teacher_ckpt_sha256, rule_config, encoder_version, and seed alignment)",
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/v7_sl_data_30k"))
    args = parser.parse_args()

    # Verify mahjong_rust is importable before launching workers
    import mahjong_rust

    if args.encoder_version == "v9":
        if hasattr(mahjong_rust, "v9_dims"):
            assert mahjong_rust.v9_dims() == (
                V7_NUM_TILES,
                V9_TILE_DIM,
                V9_OPP_DIM,
                V9_GLOBAL_DIM,
                V9_SEQ_LEN,
                V9_SEQ_META_DIM,
                V7_ACTION_SIZE,
            )
    elif args.encoder_version == "v8":
        assert mahjong_rust.v8_dims() == (
            V7_NUM_TILES,
            V8_TILE_DIM,
            V8_GLOBAL_DIM,
            V8_SEQ_LEN,
            V8_SEQ_META_DIM,
            V7_ACTION_SIZE,
        )
    else:
        assert mahjong_rust.v7_dims() == (
            V7_NUM_TILES,
            V7_TILE_DIM,
            V7_GLOBAL_DIM,
            V7_SEQ_LEN,
            V7_SEQ_META_DIM,
            V7_ACTION_SIZE,
        )

    teacher_names = [x.strip() for x in args.teachers.split(",") if x.strip()]
    record_names = [x.strip() for x in args.record_teachers.split(",") if x.strip()]
    if record_names:
        unknown_rec = set(record_names) - set(teacher_names)
        if unknown_rec:
            raise ValueError(f"--record-teachers {unknown_rec} must appear in --teachers {teacher_names}")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"

    from play.ai import DEFAULT_V7_PPO

    resolved_teacher_ckpt = args.teacher_ckpt if args.teacher_ckpt is not None else DEFAULT_V7_PPO
    teacher_ckpt_sha = _file_sha256(resolved_teacher_ckpt)
    base_rule_meta = _base_rule_dict(active_rule_config())
    with_oracle = not args.no_oracle
    with_gen4_oracle = bool(with_oracle and (args.with_gen4_oracle or args.with_gen6_oracle))
    with_gen6_oracle = bool(with_oracle and args.with_gen6_oracle)
    num_shards = (args.games + args.shard_games - 1) // args.shard_games

    existing: dict[int, dict] = {}
    preserved_extra: dict[int, dict] = {}
    if args.resume:
        if manifest_path.exists():
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            old_by_idx = {int(sh["shard_idx"]): sh for sh in old.get("shards", [])}
            for s_idx in range(num_shards):
                expected_file = args.out / f"shard_{s_idx:04d}.npz"
                if s_idx in old_by_idx:
                    sh = old_by_idx[s_idx]
                    sh_path = args.out / sh["file"]
                    s_seed = args.seed_start + s_idx * args.shard_games
                    s_games = min(args.shard_games, args.games - s_idx * args.shard_games)
                    _verify_resumed_shard(
                        sh_path,
                        sh,
                        expected_shard_idx=s_idx,
                        expected_seed_start=s_seed,
                        expected_games=s_games,
                        expected_encoder_version=f"rust.encoder.{args.encoder_version}",
                        expected_rule_mix=args.rule_mix or "default",
                        expected_base_rule=base_rule_meta,
                        expected_teachers=teacher_names,
                        expected_record_teachers=record_names or teacher_names,
                        expected_teacher_ckpt_sha=teacher_ckpt_sha,
                        expected_record_all_aux=args.record_all_aux,
                        expected_with_oracle=with_oracle,
                        expected_with_gen4_oracle=with_gen4_oracle,
                        expected_with_gen6_oracle=with_gen6_oracle,
                        expected_keep_forced=args.keep_forced,
                        allow_teacher_switch=args.allow_teacher_switch,
                    )
                    existing[s_idx] = sh
                elif expected_file.is_file():
                    raise ValueError(
                        f"Resume error: untracked orphan shard {expected_file.name} exists on disk without manifest entry"
                    )
            for s_idx, sh in old_by_idx.items():
                if s_idx >= num_shards and (args.out / sh["file"]).is_file():
                    preserved_extra[s_idx] = sh
        else:
            orphans = sorted(args.out.glob("shard_*.npz"))
            if orphans:
                raise ValueError(
                    f"Resume error: found {len(orphans)} orphan shard(s) ({orphans[0].name}..) without manifest.json"
                )

    tasks = []
    for s_idx in range(num_shards):
        if s_idx in existing:
            continue
        s_seed = args.seed_start + s_idx * args.shard_games
        s_games = min(args.shard_games, args.games - s_idx * args.shard_games)
        tasks.append(
            (
                s_idx,
                s_seed,
                s_games,
                teacher_names,
                record_names,
                args.keep_forced,
                with_oracle,
                with_gen4_oracle,
                with_gen6_oracle,
                args.encoder_version,
                args.rule_mix,
                args.record_all_aux,
                str(resolved_teacher_ckpt),
                teacher_ckpt_sha,
                str(args.out),
            )
        )

    print(
        f"{args.encoder_version} SL data gen: teachers={teacher_names} record={record_names or 'ALL'} "
        f"all_aux={args.record_all_aux} | rule_mix={args.rule_mix or 'default'} | "
        f"oracle_aux={with_oracle} gen4_aux={with_gen4_oracle} gen6_aux={with_gen6_oracle} | total_games={args.games} ({num_shards} shards) | "
        f"resumed={len(existing)} | pending={len(tasks)} | workers={args.workers}",
        flush=True,
    )

    t0 = time.time()
    completed = {**preserved_extra, **existing}

    def _save_manifest() -> None:
        shards_sorted = [completed[k] for k in sorted(completed.keys())]
        tot_enum_comp = sum((s.get("arbiter") or {}).get("enum_complete", 0) for s in shards_sorted)
        tot_enum_lim = sum((s.get("arbiter") or {}).get("enum_limit", 0) for s in shards_sorted)
        tot_overrides = sum((s.get("arbiter") or {}).get("overrides", 0) for s in shards_sorted)
        tot_ov_deals = sum((s.get("arbiter") or {}).get("unique_override_deals", 0) for s in shards_sorted)
        agg_reasons: dict[str, int] = {}
        for s in shards_sorted:
            for rk, rv in ((s.get("arbiter") or {}).get("reasons") or {}).items():
                agg_reasons[rk] = agg_reasons.get(rk, 0) + int(rv)
        payload = {
            "version": "v9_sl_npz_v6" if args.encoder_version == "v9" else (
                "v8_sl_npz_v5" if args.encoder_version == "v8" else (
                    "v7_sl_npz_v3" if with_gen4_oracle else ("v7_sl_npz_v2" if with_oracle else "v7_sl_npz_v1")
                )
            ),
            "encoder_version": f"rust.encoder.{args.encoder_version}",
            "rule_mix": args.rule_mix or "default",
            "teachers": teacher_names,
            "record_teachers": record_names or teacher_names,
            "teacher_ckpt": str(resolved_teacher_ckpt),
            "teacher_ckpt_sha256": teacher_ckpt_sha,
            "record_all_aux": args.record_all_aux,
            "with_oracle": with_oracle,
            "with_gen4_oracle": with_gen4_oracle,
            "with_gen6_oracle": with_gen6_oracle,
            "seed_start": args.seed_start,
            "total_games": sum(s["games"] for s in shards_sorted),
            "total_samples": sum(s["samples"] for s in shards_sorted),
            "total_teacher_samples": sum(s.get("teacher_samples", s["samples"]) for s in shards_sorted),
            "arbiter_summary": {
                "enum_complete": tot_enum_comp,
                "enum_limit": tot_enum_lim,
                "overrides": tot_overrides,
                "unique_override_deals": tot_ov_deals,
                "reasons": agg_reasons,
            },
            "total_size_mb": round(sum(s["size_mb"] for s in shards_sorted), 2),
            "dims": (
                [V7_NUM_TILES, V9_TILE_DIM, V9_OPP_DIM, V9_GLOBAL_DIM, V9_SEQ_LEN, V9_SEQ_META_DIM, V7_ACTION_SIZE]
                if args.encoder_version == "v9"
                else list(mahjong_rust.v8_dims() if args.encoder_version == "v8" else mahjong_rust.v7_dims())
            ),
            "shards": shards_sorted,
        }
        tmp = manifest_path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, manifest_path)

    if tasks:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(teacher_names, str(resolved_teacher_ckpt)),
        ) as ex:
            done_now = 0
            for res in ex.map(_generate_shard, tasks):
                completed[res["shard_idx"]] = res
                done_now += 1
                _save_manifest()
                elapsed = time.time() - t0
                rate_s = done_now / max(1e-6, elapsed)
                eta = (len(tasks) - done_now) / max(1e-6, rate_s)
                tot_samples = sum(s["samples"] for s in completed.values())
                tot_mb = sum(s["size_mb"] for s in completed.values())
                print(
                    f"  [shard {res['shard_idx']:04d} | {len(completed)}/{num_shards}] "
                    f"+{res['samples']:,} samples ({res['size_mb']:.1f} MB, {res['elapsed_sec']:.1f}s) | "
                    f"total={tot_samples:,} ({tot_mb:.1f} MB) | ETA ~{eta:.0f}s",
                    flush=True,
                )
    else:
        _save_manifest()

    tot_games = sum(s["games"] for s in completed.values())
    tot_samples = sum(s["samples"] for s in completed.values())
    tot_mb = sum(s["size_mb"] for s in completed.values())
    print(
        f"\nDone: {tot_games:,} games, {tot_samples:,} samples, {tot_mb:.1f} MB -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
