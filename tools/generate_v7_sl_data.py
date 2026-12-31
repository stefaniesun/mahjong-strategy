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
from engine.config import active_rule_config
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
)
from play.session import action_to_dict, next_actor
from policies.decision_boundary import choose_policy_action
from policies.tile_seq_policy import engine_action_to_index
from state.action_space import action_to_index

_WORKER_TEACHERS: dict[str, object] = {}
_WORKER_CFG = None
_CACHE_MODULES = ("assistant.winner_inference", "assistant.swap_v2", "assistant.swap_v1")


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


def _init_worker(teacher_names: list[str]) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    global _WORKER_TEACHERS, _WORKER_CFG
    _WORKER_CFG = active_rule_config()
    _WORKER_TEACHERS = {}

    from assistant.bot import AssistantPolicy
    from assistant.zoo import load_version, parse_zoo_spec
    from play.ai import DEFAULT_V7_PPO
    from policies.rule_policy import RulePolicy
    from policies.rule_policy_plus import PlusConfig, RulePlusPolicy
    from policies.tile_seq_policy import TileSeqPolicy

    if any(
        n in ("v7_ppo", "v7_ppo_rand", "gen1_ppo") or n.startswith("v7_ppo:")
        for n in teacher_names
    ):
        import torch

        torch.set_num_threads(1)

    for name in set(teacher_names):
        if name == "teacher_v1":
            _WORKER_TEACHERS[name] = _TeacherV1Policy()
        elif name == "v7_ppo":
            _WORKER_TEACHERS[name] = TileSeqPolicy(DEFAULT_V7_PPO, device="cpu", stochastic=False)
        elif name == "v7_ppo_rand":
            _WORKER_TEACHERS[name] = TileSeqPolicy(DEFAULT_V7_PPO, device="cpu", stochastic=True, temperature=0.45)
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


def _generate_shard(args: tuple) -> dict:
    shard_idx, seed_start, num_games, teacher_names, record_names, keep_forced, with_oracle, with_gen4_oracle, out_dir_str = args
    import mahjong_rust

    record_set = set(record_names) if record_names else None
    record_sorted = sorted(record_set) if record_set else []

    out_dir = Path(out_dir_str)
    shard_path = out_dir / f"shard_{shard_idx:04d}.npz"
    tmp_path = out_dir / f"shard_{shard_idx:04d}.tmp.npz"
    cfg = _WORKER_CFG

    t0 = time.time()
    rng = random.Random(seed_start * 10007 + shard_idx * 97 + 13)

    tile_list: list[np.ndarray] = []
    glob_list: list[np.ndarray] = []
    seq_t_list: list[np.ndarray] = []
    seq_m_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    act_list: list[int] = []
    score_list: list[float] = []
    phase_list: list[int] = []
    oracle_dealin_list: list[np.ndarray] = []
    oracle_loc_list: list[np.ndarray] = []
    oracle_tenpai_list: list[np.ndarray] = []
    oracle_pure_list: list[np.ndarray] = []
    oracle_active_list: list[np.ndarray] = []
    oracle_pong_trap_list: list[np.ndarray] = []
    oracle_big_dealin_list: list[np.ndarray] = []

    try:
        rs_game = mahjong_rust.RustGame(
            base_score=cfg.base_score,
            max_fan=cfg.max_fan,
            self_draw_mode=cfg.self_draw_mode,
            ming_gang_each=cfg.ming_gang_each,
            buji_gang_each=cfg.buji_gang_each,
        )
    except TypeError:
        rs_game = mahjong_rust.RustGame(
            base_score=cfg.base_score,
            max_fan=cfg.max_fan,
            self_draw_mode=cfg.self_draw_mode,
        )

    total_steps = 0
    for g in range(num_games):
        seed = seed_start + g
        dealer = seed % 4
        lineup = [rng.choice(teacher_names) for _ in range(4)]
        if record_set and not any(t in record_set for t in lineup):
            lineup[rng.randrange(4)] = rng.choice(record_sorted)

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

        steps = 0
        while not py_game.state.finished and steps < 1000:
            actor = next_actor(py_game)
            if actor is None:
                break
            legal = py_game.legal_actions(actor)
            t_name = lineup[actor]
            pol = _WORKER_TEACHERS[t_name]
            if getattr(pol, "uses_rust_v7", False):
                act = pol.choose_from_rust(rs_game, actor, legal)
            elif hasattr(pol, "choose_from_game"):
                act = pol.choose_from_game(py_game.state, rec, actor, legal)
            else:
                act = choose_policy_action(py_game.state, actor, pol).action

            act_idx = engine_action_to_index(act)
            should_record = (record_set is None or t_name in record_set) and (keep_forced or len(legal) > 1)

            if should_record:
                tile_f, glob_f, seq_t, seq_m, mask_b = rs_game.encode_v7(actor)
                if not mask_b[act_idx]:
                    raise RuntimeError(
                        f"Lockstep legality mismatch at seed={seed} step={steps} actor={actor} act_idx={act_idx}"
                    )
                tile_list.append(np.asarray(tile_f, dtype=np.float16).reshape(V7_NUM_TILES, V7_TILE_DIM))
                glob_list.append(np.asarray(glob_f, dtype=np.float16))
                seq_t_list.append(np.asarray(seq_t, dtype=np.uint8))
                seq_m_list.append(np.asarray(seq_m, dtype=np.float16).reshape(V7_SEQ_LEN, V7_SEQ_META_DIM))
                mask_list.append(np.asarray(mask_b, dtype=np.bool_))
                act_list.append(act_idx)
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
                if with_oracle:
                    o_deal, o_loc, o_tp, o_pure, o_act = extract_oracle_labels(py_game.state, actor)
                    oracle_dealin_list.append(o_deal)
                    oracle_loc_list.append(o_loc)
                    oracle_tenpai_list.append(o_tp)
                    oracle_pure_list.append(o_pure)
                    oracle_active_list.append(o_act)
                    if with_gen4_oracle:
                        o_pt, o_bd = extract_gen4_oracle_labels(py_game.state, actor, cfg)
                        oracle_pong_trap_list.append(o_pt)
                        oracle_big_dealin_list.append(o_bd)

            rec.step(actor, act)
            rs_game.step_index(actor, act_idx)
            steps += 1
            total_steps += 1

        final_scores = py_game.state.scores
        for a in game_actors:
            score_list.append(float(final_scores[a]))
        assert len(score_list) == len(act_list) and len(score_list) - game_sample_start == len(game_actors)

    n = len(act_list)
    arrays: dict[str, np.ndarray] = {
        "tile_obs": np.stack(tile_list, axis=0) if n else np.zeros((0, V7_NUM_TILES, V7_TILE_DIM), dtype=np.float16),
        "global_obs": np.stack(glob_list, axis=0) if n else np.zeros((0, V7_GLOBAL_DIM), dtype=np.float16),
        "seq_tiles": np.stack(seq_t_list, axis=0) if n else np.zeros((0, V7_SEQ_LEN), dtype=np.uint8),
        "seq_meta": np.stack(seq_m_list, axis=0) if n else np.zeros((0, V7_SEQ_LEN, V7_SEQ_META_DIM), dtype=np.float16),
        "legal_mask": np.stack(mask_list, axis=0) if n else np.zeros((0, V7_ACTION_SIZE), dtype=np.bool_),
        "action_idx": np.asarray(act_list, dtype=np.int16),
        "final_score": np.asarray(score_list, dtype=np.float32),
        "phase_id": np.asarray(phase_list, dtype=np.uint8),
    }
    if with_oracle:
        arrays["oracle_dealin"] = np.stack(oracle_dealin_list, axis=0) if n else np.zeros((0, V7_NUM_TILES), dtype=np.uint8)
        arrays["oracle_tile_loc"] = np.stack(oracle_loc_list, axis=0) if n else np.zeros((0, V7_NUM_TILES, 4), dtype=np.uint8)
        arrays["oracle_opp_tenpai"] = np.stack(oracle_tenpai_list, axis=0) if n else np.zeros((0, 3), dtype=np.uint8)
        arrays["oracle_opp_pure"] = np.stack(oracle_pure_list, axis=0) if n else np.zeros((0, 3, 3), dtype=np.uint8)
        arrays["oracle_opp_active"] = np.stack(oracle_active_list, axis=0) if n else np.zeros((0, 3), dtype=np.uint8)
        if with_gen4_oracle:
            arrays["oracle_pong_trap"] = np.stack(oracle_pong_trap_list, axis=0) if n else np.zeros((0, V7_NUM_TILES), dtype=np.uint8)
            arrays["oracle_big_dealin"] = np.stack(oracle_big_dealin_list, axis=0) if n else np.zeros((0, V7_NUM_TILES), dtype=np.uint8)
    np.savez_compressed(tmp_path, **arrays)
    os.replace(tmp_path, shard_path)
    _release_caches()

    elapsed = time.time() - t0
    size_mb = shard_path.stat().st_size / (1024 * 1024)
    return {
        "shard_idx": shard_idx,
        "file": shard_path.name,
        "seed_start": seed_start,
        "games": num_games,
        "samples": n,
        "steps": total_steps,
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
        "--keep-forced",
        action="store_true",
        help="Also record trivial single-legal-action steps (default: skip them)",
    )
    parser.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 4) - 1))
    parser.add_argument("--resume", action="store_true", help="Skip shards already completed in manifest")
    parser.add_argument("--out", type=Path, default=Path("outputs/v7_sl_data_30k"))
    args = parser.parse_args()

    # Verify mahjong_rust is importable before launching workers
    import mahjong_rust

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

    existing: dict[int, dict] = {}
    if args.resume and manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        for sh in old.get("shards", []):
            if (args.out / sh["file"]).is_file():
                existing[int(sh["shard_idx"])] = sh

    with_oracle = not args.no_oracle
    with_gen4_oracle = bool(with_oracle and args.with_gen4_oracle)
    tasks = []
    num_shards = (args.games + args.shard_games - 1) // args.shard_games
    for s_idx in range(num_shards):
        if s_idx in existing:
            continue
        s_seed = args.seed_start + s_idx * args.shard_games
        s_games = min(args.shard_games, args.games - s_idx * args.shard_games)
        tasks.append((s_idx, s_seed, s_games, teacher_names, record_names, args.keep_forced, with_oracle, with_gen4_oracle, str(args.out)))

    print(
        f"v7 SL data gen: teachers={teacher_names} record={record_names or 'ALL'} | oracle_aux={with_oracle} gen4_aux={with_gen4_oracle} | total_games={args.games} ({num_shards} shards) | "
        f"resumed={len(existing)} | pending={len(tasks)} | workers={args.workers}",
        flush=True,
    )

    t0 = time.time()
    completed = dict(existing)

    def _save_manifest() -> None:
        shards_sorted = [completed[k] for k in sorted(completed.keys())]
        payload = {
            "version": "v7_sl_npz_v3" if with_gen4_oracle else ("v7_sl_npz_v2" if with_oracle else "v7_sl_npz_v1"),
            "teachers": teacher_names,
            "record_teachers": record_names or teacher_names,
            "with_oracle": with_oracle,
            "with_gen4_oracle": with_gen4_oracle,
            "seed_start": args.seed_start,
            "total_games": sum(s["games"] for s in shards_sorted),
            "total_samples": sum(s["samples"] for s in shards_sorted),
            "total_size_mb": round(sum(s["size_mb"] for s in shards_sorted), 2),
            "v7_dims": list(mahjong_rust.v7_dims()),
            "shards": shards_sorted,
        }
        tmp = manifest_path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, manifest_path)

    if tasks:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(teacher_names,),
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
