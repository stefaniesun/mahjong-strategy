"""Public-only Gen2 Neural Advisor (`best_v7_ppo.pt` + calibrated `best_v7_sl.pt`) for `decision_review`.

Strictly zero ground-truth access: consumes only the same public table state, discard timeline,
and viewer's own hand/swap info via `encode_v7_from_game`, then enforces hard public Mahjong
conservation constraints (void suits, incompatible melds, empty wall, proven-unready seats).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from engine.actions import Action
from engine.tiles import SUITS
from play.ai import DEFAULT_V7_PPO
from policies.exact_endgame_arbiter import arbitrate_with_exact_endgame
from policies.tile_seq_policy import (
    encode_v7_from_game,
    encode_v8_from_game,
    encode_v9_from_game,
    engine_action_to_index,
    extract_public_opponent_evidence_tags,
    load_tile_seq_model,
)
from state.action_space import action_to_index
from play.session import action_to_dict

ROOT = Path(__file__).resolve().parents[1]
_V10_SL_BELIEF = ROOT / "training_artifacts" / "v10_gen6_universal_belief" / "best_v7_sl.pt"
_V9_SL_BELIEF = ROOT / "training_artifacts" / "v9_gen5_closed_loop" / "best_v7_sl.pt"
_V8_SL_BELIEF = ROOT / "training_artifacts" / "v8_gen4_multirule" / "best_v7_sl.pt"
_V7_SL_BELIEF = ROOT / "training_artifacts" / "v7_gen3_cross_attn" / "best_v7_sl.pt"
DEFAULT_V7_SL_BELIEF = (
    _V10_SL_BELIEF
    if _V10_SL_BELIEF.is_file()
    else (
        _V9_SL_BELIEF
        if _V9_SL_BELIEF.is_file()
        else (_V8_SL_BELIEF if _V8_SL_BELIEF.is_file() else _V7_SL_BELIEF)
    )
)
SUIT_CODES = ("W", "T", "B")


class NeuralGen2Advisor:
    """CPU Neural Advisor (<2 ms/step in unified Gen3+ single-pass mode):
    - Gen3+ (`enable_cross_attn=True, enable_aux_heads=True`): single unified `best_v7_ppo.pt`
      forward pass produces BOTH policy/value AND online-calibrated 4-head Oracle beliefs!
    - Legacy Gen2 fallback (`enable_cross_attn=False`): pairs `best_v7_ppo.pt` (policy/value)
      with separate `sl_path` (`best_v7_sl.pt`) for calibrated 4-head beliefs.
    """

    def __init__(
        self,
        ppo_path: Path = DEFAULT_V7_PPO,
        sl_path: Path | None = None,
    ) -> None:
        self.device = torch.device("cpu")
        self.ppo_model = None
        self.ppo_meta: dict[str, Any] = {}
        self.sl_model = None
        self.sl_meta: dict[str, Any] = {}
        self.unified_beliefs: bool = False

        if ppo_path.is_file():
            self.ppo_model, self.ppo_meta = load_tile_seq_model(ppo_path, self.device)
            cfg = self.ppo_model.config
            # Gen3+ trained with online --ppo-aux-coef keeps all 4 belief heads sharper than SL
            if getattr(cfg, "enable_aux_heads", False) and getattr(cfg, "enable_cross_attn", False):
                self.unified_beliefs = True

        if not self.unified_beliefs:
            fallback_sl = sl_path if sl_path is not None else DEFAULT_V7_SL_BELIEF
            if fallback_sl is not None and fallback_sl.is_file():
                self.sl_model, self.sl_meta = load_tile_seq_model(fallback_sl, self.device)
                if not getattr(self.sl_model.config, "enable_aux_heads", False):
                    self.sl_model = None
        elif sl_path is not None and sl_path.is_file():
            # Explicit sl_path override still honored if caller requests it
            self.sl_model, self.sl_meta = load_tile_seq_model(sl_path, self.device)
            if not getattr(self.sl_model.config, "enable_aux_heads", False):
                self.sl_model = None
            else:
                self.unified_beliefs = False

    @property
    def available(self) -> bool:
        return self.ppo_model is not None or self.sl_model is not None

    @torch.no_grad()
    def evaluate(
        self,
        engine_state: Any,
        recorder: Any,
        viewer: int,
        legal_actions: Sequence[Action],
        *,
        snapshot_dict: dict[str, Any],
        strategy_dict: dict[str, Any],
        enumeration: dict[str, Any] | None = None,
        winner_beliefs: list[dict[str, Any]] | None = None,
        known_tiles_by_seat: dict[int, list[str]] | None = None,
    ) -> dict[str, Any]:
        if not self.available or engine_state.finished:
            return {"available": False}

        # Encode strictly public + viewer-own-hand V7/V8/V9 features matching checkpoint schema
        enc_actions = list(legal_actions)
        primary_model = self.ppo_model if self.ppo_model is not None else self.sl_model
        is_v9 = bool(primary_model is not None and primary_model.config.is_v9)
        is_v8 = bool(primary_model is not None and primary_model.config.is_v8)
        opp_obs = None
        if is_v9:
            tile_np, opp_np, glob_np, seq_t_np, seq_m_np, mask_np = encode_v9_from_game(
                engine_state, recorder, viewer, enc_actions
            )
            opp_obs = torch.from_numpy(opp_np).unsqueeze(0).to(self.device)
        else:
            enc_fn = encode_v8_from_game if is_v8 else encode_v7_from_game
            tile_np, glob_np, seq_t_np, seq_m_np, mask_np = enc_fn(
                engine_state, recorder, viewer, enc_actions
            )
        tile_obs = torch.from_numpy(tile_np).unsqueeze(0).to(self.device)
        global_obs = torch.from_numpy(glob_np).unsqueeze(0).to(self.device)
        seq_tiles = torch.from_numpy(seq_t_np).unsqueeze(0).to(self.device)
        seq_meta = torch.from_numpy(seq_m_np).unsqueeze(0).to(self.device)
        legal_mask = (
            torch.from_numpy(mask_np).unsqueeze(0).to(self.device)
            if enc_actions
            else None
        )

        upd = self.ppo_meta.get("update")
        ep = self.sl_meta.get("epoch")
        ppo_cfg = self.ppo_model.config if self.ppo_model is not None else None
        if ppo_cfg is not None and (
            getattr(ppo_cfg, "enable_gen6_belief_heads", False)
            or getattr(ppo_cfg, "is_v9", False)
        ):
            gen_tag = "Gen6"
            arch_note = "通用牌序·守恒推理"
        elif ppo_cfg is not None and (
            getattr(ppo_cfg, "enable_belief_feedback", False)
            or getattr(ppo_cfg, "enable_qidu_aux_head", False)
        ):
            gen_tag = "Gen5"
            arch_note = "闭环·7头"
        elif ppo_cfg is not None and getattr(ppo_cfg, "enable_gen4_aux_heads", False):
            gen_tag = "Gen4"
            arch_note = "Cross-Attn·6头"
        elif ppo_cfg is not None and getattr(ppo_cfg, "enable_cross_attn", False):
            gen_tag = "Gen3"
            arch_note = "Cross-Attn"
        else:
            gen_tag = "Gen2"
            arch_note = "v7 PPO"

        out: dict[str, Any] = {
            "available": True,
            "gen_tag": gen_tag,
            "unified_beliefs": self.unified_beliefs,
            "ppo_label": f"{gen_tag} 冠军 ({arch_note} · {upd}轮)" if upd else f"{gen_tag} 冠军 ({arch_note})",
            "sl_label": (
                f"{gen_tag} 单权重读牌头 ({upd}轮)"
                if self.unified_beliefs and upd
                else (f"Oracle 读牌网 (ep{ep})" if ep else "Oracle 读牌网")
            ),
            "value_pts": None,
            "recommended_action_id": None,
            "raw_neural_action_id": None,
            "endgame_arbiter": None,
            "agrees_with_strategy": None,
            "top_actions": [],
            "action_probs": {},
            "dealin_prob": None,
            "pong_trap_prob": None,
            "big_dealin_prob": None,
            "tile_location": None,
            "opp_tenpai": None,
            "opp_pure_suit": None,
            "opponent_profiles": None,
        }

        # 1. Policy/Value + unified single-pass 4-head Oracle beliefs when enabled
        unified_aux = None
        if self.ppo_model is not None and enc_actions and legal_mask is not None:
            if self.unified_beliefs and engine_state.phase == "play":
                ppo_out = self.ppo_model.forward_with_aux(
                    tile_obs, global_obs, seq_tiles, seq_meta, legal_mask=legal_mask, opp_obs=opp_obs
                )
                unified_aux = ppo_out
            else:
                ppo_out = self.ppo_model(
                    tile_obs, global_obs, seq_tiles, seq_meta, legal_mask=legal_mask, opp_obs=opp_obs
                )
            val_pts = round(float(ppo_out.value[0].item()) * 10.0, 2)
            probs = torch.softmax(ppo_out.policy_logits[0], dim=-1).cpu().numpy()

            seen_ids: list[int] = []
            for act in enc_actions:
                aid = action_to_index(action_to_dict(act))
                v7_idx = engine_action_to_index(act)
                if aid not in out["action_probs"]:
                    out["action_probs"][str(aid)] = round(float(probs[v7_idx]), 4)
                    seen_ids.append(aid)

            ranked_ids = sorted(seen_ids, key=lambda i: out["action_probs"][str(i)], reverse=True)
            out["top_actions"] = [
                {"action_id": aid, "prob": out["action_probs"][str(aid)]}
                for aid in ranked_ids[:5]
            ]
            if ranked_ids:
                best_id = ranked_ids[0]
                out["raw_neural_action_id"] = best_id
                if engine_state.phase == "play" and enumeration is not None:
                    snap_cands = (snapshot_dict.get("candidates") or {}).get("table", {}).get("candidates") or []
                    arb_id, arb_rsn, arb_det = arbitrate_with_exact_endgame(
                        lead_action_id=best_id,
                        action_probs=out["action_probs"],
                        candidates=snap_cands,
                        endgame=enumeration,
                        wall_count=len(engine_state.wall),
                    )
                    if arb_rsn is not None and arb_id in seen_ids and arb_id != best_id:
                        out["endgame_arbiter"] = {
                            "from_action_id": best_id,
                            "to_action_id": arb_id,
                            "reason": arb_rsn,
                            "detail": arb_det,
                        }
                        best_id = arb_id
                strat_ids = strategy_dict.get("recommended_action_ids") or []
                out["recommended_action_id"] = best_id
                out["agrees_with_strategy"] = bool(strat_ids and strat_ids[0] == best_id)
            out["value_pts"] = val_pts

        # 2. Calibrated 4/6/7-head + Gen6 dense Oracle Beliefs (only active during play phase)
        if engine_state.phase == "play":
            dealin_raw = loc_raw = tenpai_raw = pure_raw = pong_trap_raw = big_dealin_raw = qidu_raw = None
            opp_hand_exp_raw = opp_dealin_raw = opp_pong_raw = opp_shanten_raw = opp_fan_raw = None
            if unified_aux is not None and unified_aux.dealin_logits is not None:
                dealin_raw = torch.sigmoid(unified_aux.dealin_logits)[0].cpu().numpy()
                loc_raw = torch.softmax(unified_aux.tile_loc_logits, dim=-1)[0].cpu().numpy()
                tenpai_raw = torch.sigmoid(unified_aux.opp_tenpai_logits)[0].cpu().numpy()
                pure_raw = torch.sigmoid(unified_aux.opp_pure_logits)[0].cpu().numpy()
                if getattr(unified_aux, "pong_trap_logits", None) is not None:
                    pong_trap_raw = torch.sigmoid(unified_aux.pong_trap_logits)[0].cpu().numpy()
                if getattr(unified_aux, "big_dealin_logits", None) is not None:
                    big_dealin_raw = torch.sigmoid(unified_aux.big_dealin_logits)[0].cpu().numpy()
                if getattr(unified_aux, "opp_qidu_logits", None) is not None:
                    qidu_raw = torch.sigmoid(unified_aux.opp_qidu_logits)[0].cpu().numpy()
                if getattr(unified_aux, "opp_hand_exp", None) is not None:
                    opp_hand_exp_raw = unified_aux.opp_hand_exp[0].float().cpu().numpy()
                if getattr(unified_aux, "opp_dealin_logits", None) is not None:
                    opp_dealin_raw = torch.sigmoid(unified_aux.opp_dealin_logits)[0].float().cpu().numpy()
                if getattr(unified_aux, "opp_pong_trap_logits", None) is not None:
                    opp_pong_raw = torch.sigmoid(unified_aux.opp_pong_trap_logits)[0].float().cpu().numpy()
                if getattr(unified_aux, "opp_shanten_logits", None) is not None:
                    opp_shanten_raw = torch.softmax(unified_aux.opp_shanten_logits, dim=-1)[0].float().cpu().numpy()
                if getattr(unified_aux, "opp_fan_logits", None) is not None:
                    opp_fan_raw = torch.softmax(unified_aux.opp_fan_logits, dim=-1)[0].float().cpu().numpy()
            else:
                belief_model = self.sl_model
                if (
                    belief_model is None
                    and self.ppo_model is not None
                    and getattr(self.ppo_model.config, "enable_aux_heads", False)
                ):
                    belief_model = self.ppo_model
                if belief_model is not None:
                    b_tile, b_glob, b_st, b_sm, b_opp = tile_obs, global_obs, seq_tiles, seq_meta, opp_obs
                    if belief_model.config.is_v9 != is_v9 or belief_model.config.is_v8 != is_v8:
                        if belief_model.config.is_v9:
                            bt, bo, bg, bs, bm, _ = encode_v9_from_game(engine_state, recorder, viewer, enc_actions)
                            b_opp = torch.from_numpy(bo).unsqueeze(0).to(self.device)
                        else:
                            bfn = encode_v8_from_game if belief_model.config.is_v8 else encode_v7_from_game
                            bt, bg, bs, bm, _ = bfn(engine_state, recorder, viewer, enc_actions)
                            b_opp = None
                        b_tile = torch.from_numpy(bt).unsqueeze(0).to(self.device)
                        b_glob = torch.from_numpy(bg).unsqueeze(0).to(self.device)
                        b_st = torch.from_numpy(bs).unsqueeze(0).to(self.device)
                        b_sm = torch.from_numpy(bm).unsqueeze(0).to(self.device)
                    raw = belief_model.predict_beliefs(b_tile, b_glob, b_st, b_sm, opp_obs=b_opp)
                    dealin_raw = raw["dealin_prob"][0].cpu().numpy()         # [27]
                    loc_raw = raw["tile_loc_prob"][0].cpu().numpy()          # [27, 4]
                    tenpai_raw = raw["opp_tenpai_prob"][0].cpu().numpy()     # [3]
                    pure_raw = raw["opp_pure_prob"][0].cpu().numpy()         # [3, 3]
                    if "pong_trap_prob" in raw:
                        pong_trap_raw = raw["pong_trap_prob"][0].cpu().numpy()
                    if "big_dealin_prob" in raw:
                        big_dealin_raw = raw["big_dealin_prob"][0].cpu().numpy()
                    if "opp_qidu_prob" in raw:
                        qidu_raw = raw["opp_qidu_prob"][0].cpu().numpy()
                    if "opp_hand_exp" in raw:
                        opp_hand_exp_raw = raw["opp_hand_exp"][0].float().cpu().numpy()
                    if "opp_dealin_prob" in raw:
                        opp_dealin_raw = raw["opp_dealin_prob"][0].float().cpu().numpy()
                    if "opp_pong_trap_prob" in raw:
                        opp_pong_raw = raw["opp_pong_trap_prob"][0].float().cpu().numpy()
                    if "opp_shanten_prob" in raw:
                        opp_shanten_raw = raw["opp_shanten_prob"][0].float().cpu().numpy()
                    if "opp_fan_prob" in raw:
                        opp_fan_raw = raw["opp_fan_prob"][0].float().cpu().numpy()

            evidence_tags_map = extract_public_opponent_evidence_tags(engine_state, recorder, viewer)

            if dealin_raw is not None:
                out.update(
                    _apply_public_conservation_guards(
                        engine_state=engine_state,
                        viewer=viewer,
                        dealin_raw=dealin_raw,
                        loc_raw=loc_raw,
                        tenpai_raw=tenpai_raw,
                        pure_raw=pure_raw,
                        pong_trap_raw=pong_trap_raw,
                        big_dealin_raw=big_dealin_raw,
                        qidu_raw=qidu_raw,
                        opp_hand_exp_raw=opp_hand_exp_raw,
                        opp_dealin_raw=opp_dealin_raw,
                        opp_pong_raw=opp_pong_raw,
                        opp_shanten_raw=opp_shanten_raw,
                        opp_fan_raw=opp_fan_raw,
                        evidence_tags_map=evidence_tags_map,
                        snapshot_dict=snapshot_dict,
                        enumeration=enumeration,
                        winner_beliefs=winner_beliefs or [],
                        known_tiles_by_seat=known_tiles_by_seat or {},
                    )
                )

        return out


def _apply_public_conservation_guards(
    *,
    engine_state: Any,
    viewer: int,
    dealin_raw: np.ndarray,
    loc_raw: np.ndarray,
    tenpai_raw: np.ndarray,
    pure_raw: np.ndarray,
    pong_trap_raw: np.ndarray | None = None,
    big_dealin_raw: np.ndarray | None = None,
    qidu_raw: np.ndarray | None = None,
    opp_hand_exp_raw: np.ndarray | None = None,
    opp_dealin_raw: np.ndarray | None = None,
    opp_pong_raw: np.ndarray | None = None,
    opp_shanten_raw: np.ndarray | None = None,
    opp_fan_raw: np.ndarray | None = None,
    evidence_tags_map: dict[int, list[str]] | None = None,
    snapshot_dict: dict[str, Any],
    enumeration: dict[str, Any] | None,
    winner_beliefs: list[dict[str, Any]],
    known_tiles_by_seat: dict[int, list[str]],
) -> dict[str, Any]:
    """Enforce 100% mathematical Mahjong invariants on neural belief probabilities."""
    unready_seats = set((enumeration or {}).get("proven_unready_seats") or [])
    impossible_pure: set[tuple[int, str]] = set()
    for row in (enumeration or {}).get("isolated_suits") or []:
        if row.get("pure_suit_status") == "impossible_insufficient_tiles":
            impossible_pure.add((int(row["seat"]), str(row["suit"])))
    for row in (enumeration or {}).get("pure_suit_scenarios") or []:
        if row.get("pure_suit_status") == "impossible_insufficient_tiles":
            impossible_pure.add((int(row["seat"]), str(row["suit"])))

    wb_map = {int(r["player_id"]): r for r in winner_beliefs}

    # Opponent readiness & pure-suit masks (relative offsets 1, 2, 3)
    opp_tenpai_out: dict[str, float] = {}
    opp_pure_out: dict[str, list[float]] = {}
    seat_guaranteed_safe: dict[int, bool] = {}

    for rel_idx, offset in enumerate((1, 2, 3)):
        seat = (viewer + offset) % 4
        won = bool(engine_state.won[seat])
        vs = engine_state.void_suits[seat]
        vs_code = vs.value if vs is not None else None
        known_tiles = known_tiles_by_seat.get(seat) or []
        holds_void = bool(not won and vs_code and any(t.endswith(vs_code) for t in known_tiles))
        is_unready = won or (seat in unready_seats) or holds_void
        seat_guaranteed_safe[seat] = is_unready

        opp_tenpai_out[str(seat)] = 0.0 if is_unready else round(float(np.clip(tenpai_raw[rel_idx], 0.0, 1.0)), 4)

        if won:
            wb = wb_map.get(seat)
            if wb and isinstance(wb.get("pure_suit"), list) and len(wb["pure_suit"]) == 3:
                opp_pure_out[str(seat)] = [round(float(x), 4) for x in wb["pure_suit"]]
            else:
                opp_pure_out[str(seat)] = [0.0, 0.0, 0.0]
            continue

        meld_suits = {m.tiles[0].suit.value for m in engine_state.hands[seat].melds if m.tiles}
        known_suits = {t[-1] for t in known_tiles if len(t) >= 2}
        p_row: list[float] = []
        for s_idx, s_code in enumerate(SUIT_CODES):
            if (
                vs_code == s_code
                or bool(meld_suits - {s_code})
                or bool(known_suits - {s_code})
                or (seat, s_code) in impossible_pure
            ):
                p_row.append(0.0)
            else:
                p_row.append(round(float(np.clip(pure_raw[rel_idx, s_idx], 0.0, 1.0)), 4))
        opp_pure_out[str(seat)] = p_row

    # Compute public unresolved counts first so both deal-in conservation and tile-location share them
    wall_empty = len(engine_state.wall) == 0
    snap_locs = snapshot_dict.get("beliefs", {}).get("tile_location") or []
    unres_by_idx = [
        int(snap_locs[ti]["unresolved_count"]) if ti < len(snap_locs) else 1
        for ti in range(27)
    ]

    # Deal-in probability per tile [27] with 100% exact public combinatorial safety guards:
    # A discard tile `ti` can complete a winning hand for an active non-void opponent ONLY IF:
    #   (a) opponent can hold >=1 copy of `ti` (pair / triplet / seven-pairs) -> unres[ti] >= 1, OR
    #   (b) opponent has concealed hand size >= 2 AND at least one sequence partner pair
    #       (r-2,r-1), (r-1,r+1), or (r+1,r+2) in the same suit both have unres >= 1.
    active_opps = [
        (viewer + off) % 4
        for off in (1, 2, 3)
        if not engine_state.won[(viewer + off) % 4]
    ]
    dealin_out: list[float] = []
    exact_safe_tiles: list[str] = []
    for ti in range(27):
        s_idx, rank = ti // 9, (ti % 9) + 1
        s_code = SUIT_CODES[s_idx]
        code = f"{rank}{s_code}"
        can_pair_or_triplet = unres_by_idx[ti] >= 1
        can_seq_global = (
            (rank >= 3 and unres_by_idx[ti - 2] >= 1 and unres_by_idx[ti - 1] >= 1)
            or (2 <= rank <= 8 and unres_by_idx[ti - 1] >= 1 and unres_by_idx[ti + 1] >= 1)
            or (rank <= 7 and unres_by_idx[ti + 1] >= 1 and unres_by_idx[ti + 2] >= 1)
        )
        # Only active opponents not proven unready, NOT void in s_code, and combinatorially able to win `ti`
        capable_opps = [
            opp
            for opp in active_opps
            if not seat_guaranteed_safe[opp]
            and (engine_state.void_suits[opp] is None or engine_state.void_suits[opp].value != s_code)
            and (
                can_pair_or_triplet
                or (can_seq_global and engine_state.hands[opp].size >= 2)
            )
        ]
        if not capable_opps:
            dealin_out.append(0.0)
            exact_safe_tiles.append(code)
        else:
            dealin_out.append(round(float(np.clip(dealin_raw[ti], 0.0, 1.0)), 4))

    pong_trap_out: list[float] | None = None
    if pong_trap_raw is not None:
        pong_trap_out = []
        for ti in range(27):
            s_code = SUIT_CODES[ti // 9]
            # An opponent needs >=2 unseen copies of `ti` and >=2 concealed tiles to ever pong `ti`
            can_pong_opps = (
                unres_by_idx[ti] >= 2
                and any(
                    (engine_state.void_suits[opp] is None or engine_state.void_suits[opp].value != s_code)
                    and engine_state.hands[opp].size >= 2
                    for opp in active_opps
                )
            )
            if not can_pong_opps:
                pong_trap_out.append(0.0)
            else:
                pong_trap_out.append(round(float(np.clip(pong_trap_raw[ti], 0.0, 1.0)), 4))

    big_dealin_out: list[float] | None = None
    if big_dealin_raw is not None:
        big_dealin_out = []
        for ti in range(27):
            d_p = dealin_out[ti]
            if d_p <= 0.0:
                big_dealin_out.append(0.0)
            else:
                # Monotonic probability invariant: P(deal-in >= 2 fan) <= P(any deal-in)
                big_dealin_out.append(round(min(d_p, float(np.clip(big_dealin_raw[ti], 0.0, 1.0))), 4))

    # Tile location probabilities [27] -> {wall, next, across, previous} + exact wall-lock deductions
    certain_wall_set = set((enumeration or {}).get("certain_wall") or [])
    wb_impossible: dict[int, set[str]] = {
        int(r["player_id"]): set(r.get("impossible_tiles") or [])
        for r in winner_beliefs
    }
    suit_cn = {"W": "万", "T": "条", "B": "筒"}
    seat_cn = {1: "下家", 2: "对家", 3: "上家"}

    loc_out: list[dict[str, float]] = []
    wall_locks: list[dict[str, Any]] = []
    for ti in range(27):
        unres = unres_by_idx[ti]
        s_idx, rank = ti // 9, (ti % 9) + 1
        s_code = SUIT_CODES[s_idx]
        code = f"{rank}{s_code}"
        if unres <= 0:
            loc_out.append({"wall": 0.0, "next": 0.0, "across": 0.0, "previous": 0.0})
            continue

        # Mathematical dead-isolated check: 1 unseen copy AND immediate neighbor(s) 4/4 visible
        left_dead = (rank == 1) or (unres_by_idx[ti - 1] <= 0)
        right_dead = (rank == 9) or (unres_by_idx[ti + 1] <= 0)
        is_dead_isolated = (unres == 1) and left_dead and right_dead

        vec = np.maximum(0.0, loc_raw[ti].astype(np.float64)).copy()
        if wall_empty:
            vec[0] = 0.0

        exact_zero_opps: list[int] = []
        won_excluded_names: list[str] = []
        active_void_names: list[str] = []
        active_other_names: list[str] = []
        held_by_swap = False

        for off in (1, 2, 3):
            seat = (viewer + off) % 4
            won = bool(engine_state.won[seat])
            vs = engine_state.void_suits[seat]
            vs_code = vs.value if vs is not None else None
            rel_name = seat_cn[off]

            if code in (known_tiles_by_seat.get(seat) or ()):
                held_by_swap = True
                active_other_names.append(rel_name)
                continue
            if engine_state.hands[seat].size <= 0:
                vec[off] = 0.0
                exact_zero_opps.append(off)
                continue
            if won and (vs_code == s_code or is_dead_isolated or code in wb_impossible.get(seat, ())):
                vec[off] = 0.0
                exact_zero_opps.append(off)
                won_excluded_names.append(rel_name)
                continue
            if not won and vs_code == s_code:
                active_void_names.append(rel_name)
            elif not won:
                active_other_names.append(rel_name)

        if code in certain_wall_set and not wall_empty and not held_by_swap:
            vec[0] = 1.0
            vec[1] = vec[2] = vec[3] = 0.0
            exact_zero_opps = [1, 2, 3]

        tot = float(vec.sum())
        if tot <= 1e-9:
            if not wall_empty and not held_by_swap and len(exact_zero_opps) == 3:
                loc_row = {"wall": 1.0, "next": 0.0, "across": 0.0, "previous": 0.0}
            else:
                dc_p = snap_locs[ti]["probabilities"] if ti < len(snap_locs) else {"wall": 0.25, "next": 0.25, "across": 0.25, "previous": 0.25}
                loc_row = {k: round(float(dc_p[k]), 4) for k in ("wall", "next", "across", "previous")}
        else:
            vec /= tot
            loc_row = {
                "wall": round(float(vec[0]), 4),
                "next": round(float(vec[1]), 4),
                "across": round(float(vec[2]), 4),
                "previous": round(float(vec[3]), 4),
            }
        loc_out.append(loc_row)

        if not wall_empty and not held_by_swap:
            is_exact_wall = (code in certain_wall_set) or (len(exact_zero_opps) == 3)
            is_near_wall = (
                not is_exact_wall
                and is_dead_isolated
                and loc_row["wall"] >= 0.90
                and not active_other_names
            )
            if is_exact_wall or is_near_wall:
                parts: list[str] = []
                if is_dead_isolated:
                    nbrs = []
                    if rank > 1:
                        nbrs.append(f"{rank - 1}{suit_cn[s_code]}")
                    if rank < 9:
                        nbrs.append(f"{rank + 1}{suit_cn[s_code]}")
                    parts.append(f"{'/'.join(nbrs)}全绝成死孤")
                if won_excluded_names:
                    parts.append(f"已胡{'、'.join(won_excluded_names)} 0% 不可能持有")
                if active_void_names:
                    parts.append(f"{'、'.join(active_void_names)}缺{suit_cn[s_code]}")
                if code in certain_wall_set and not parts:
                    parts.append("尾局牌池枚举确定必在牌墙")
                wall_locks.append({
                    "tile": code,
                    "unseen": unres,
                    "wall_prob": loc_row["wall"],
                    "level": "exact" if is_exact_wall else "near_certain",
                    "dead_isolated": is_dead_isolated,
                    "reason": "，".join(parts),
                })

    # Opponent seven-pairs risk assessment (0-meld invariant + real-time pair-slot pool conservation
    # deducting already-won players' proven `certain_tiles` + NN tenpai/non-pure corroboration).
    ht_by_seat = {
        int(r["player_id"]): r
        for r in (snapshot_dict.get("beliefs", {}).get("opponent_hand_type") or [])
    }
    won_certain_counts = [0] * 27
    for wb in winner_beliefs:
        for t_code in wb.get("certain_tiles") or ():
            if len(t_code) >= 2 and t_code[-1] in SUIT_CODES:
                ti = SUIT_CODES.index(t_code[-1]) * 9 + (int(t_code[:-1]) - 1)
                won_certain_counts[ti] += 1

    opp_seven_pairs_out: dict[str, dict[str, Any]] = {}
    for off in (1, 2, 3):
        seat = (viewer + off) % 4
        won = bool(engine_state.won[seat])
        has_melds = len(engine_state.hands[seat].melds) > 0
        vs = engine_state.void_suits[seat]
        vs_idx = SUIT_CODES.index(vs.value) if (vs is not None and vs.value in SUIT_CODES) else None

        if won:
            wb = wb_map.get(seat) or {}
            sp_p = 0.0 if has_melds else round(float(np.clip(wb.get("seven_pairs", 0.0), 0.0, 1.0)), 4)
            opp_seven_pairs_out[str(seat)] = {
                "prob": sp_p,
                "pair_slots": None,
                "impossible": has_melds or (wb.get("status") == "complete" and sp_p <= 1e-6),
                "dead_wait_only": False,
                "exact": wb.get("status") == "complete",
            }
            continue

        if has_melds:
            opp_seven_pairs_out[str(seat)] = {
                "prob": 0.0,
                "pair_slots": 0,
                "impossible": True,
                "dead_wait_only": False,
                "exact": True,
            }
            continue

        # Compute exact remaining pair slots outside other seats' swap floors & winners' certain tiles
        other_swap = [0] * 27
        for other_s, ktiles in known_tiles_by_seat.items():
            if other_s != seat:
                for t_code in ktiles:
                    if len(t_code) >= 2 and t_code[-1] in SUIT_CODES:
                        ti = SUIT_CODES.index(t_code[-1]) * 9 + (int(t_code[:-1]) - 1)
                        other_swap[ti] += 1
        pair_slots = 0
        non_void_avail = 0
        for ti in range(27):
            if vs_idx is not None and (ti // 9) == vs_idx:
                continue
            rem = max(0, unres_by_idx[ti] - won_certain_counts[ti] - other_swap[ti])
            non_void_avail += rem
            pair_slots += rem // 2

        concealed_sz = engine_state.hands[seat].size
        impossible = (pair_slots < 6) or (concealed_sz > 0 and non_void_avail < concealed_sz)
        dead_only = (not impossible) and (pair_slots == 6)

        base_sp = float((ht_by_seat.get(seat) or {}).get("seven_pairs", 0.0))
        nn_qd_p = float(np.clip(qidu_raw[off - 1], 0.0, 1.0)) if qidu_raw is not None else None
        if impossible:
            sp_prob = 0.0
        elif nn_qd_p is not None:
            pool_cap = 0.25 if dead_only else (0.65 if pair_slots <= 8 else 1.0)
            fused_qd = 0.65 * nn_qd_p + 0.35 * base_sp
            if nn_qd_p >= 0.45:
                fused_qd = max(fused_qd, nn_qd_p)
            sp_prob = round(float(np.clip(fused_qd * pool_cap, 0.0, 0.96)), 4)
        else:
            # Apply tighter winner-certain-adjusted pool factor
            pool_cap = 0.22 if dead_only else (0.55 if pair_slots <= 8 else (0.80 if pair_slots <= 10 else 1.0))
            tp_nn = float(opp_tenpai_out.get(str(seat), 0.0))
            max_pure = max(opp_pure_out.get(str(seat), [0.0]))
            # Corroboration: 0-meld + high NN tenpai + non-pure + middle-discard 7-pairs tell
            corrob = 1.0
            if base_sp >= 0.22 and tp_nn >= 0.55 and max_pure < 0.35:
                corrob = 1.0 + 0.32 * min(1.0, (tp_nn - 0.50) / 0.40)
            elif seat_guaranteed_safe.get(seat, False):
                corrob = 0.35
            sp_prob = round(float(np.clip(base_sp * pool_cap * corrob, 0.0, 0.88)), 4)

        opp_seven_pairs_out[str(seat)] = {
            "prob": sp_prob,
            "pair_slots": pair_slots,
            "impossible": impossible,
            "dead_wait_only": dead_only,
            "exact": False,
        }

    # Per-opponent progressive reading profiles (public evidence_tags active immediately on Gen5+;
    # dense shanten / fan / suspected_waits / suspected_hand_tiles active on Gen6 checkpoints)
    opponent_profiles: dict[str, dict[str, Any]] = {}
    for rel_idx, off in enumerate((1, 2, 3)):
        seat = (viewer + off) % 4
        won = bool(engine_state.won[seat])
        vs = engine_state.void_suits[seat]
        vs_code = vs.value if vs is not None else None
        is_unready = seat_guaranteed_safe.get(seat, False)
        prof: dict[str, Any] = {
            "seat": seat,
            "rel_seat": seat_cn[off],
            "won": won,
            "void_suit": vs_code,
            "tenpai_prob": opp_tenpai_out.get(str(seat), 0.0),
            "pure_suit": opp_pure_out.get(str(seat), [0.0, 0.0, 0.0]),
            "seven_pairs": opp_seven_pairs_out.get(str(seat)),
            "evidence_tags": list((evidence_tags_map or {}).get(seat, ())),
            "shanten_probs": None,
            "expected_fan_if_tenpai": None,
            "fan_probs": None,
            "suspected_waits": [],
            "suspected_hand_tiles": [],
        }
        if not won and opp_shanten_raw is not None:
            sp = np.maximum(0.0, opp_shanten_raw[rel_idx].astype(np.float64)).copy()
            if is_unready:
                sp[0] = 0.0
            s_tot = float(sp.sum())
            if s_tot > 1e-9:
                sp /= s_tot
            else:
                sp = np.array([0.0, 0.34, 0.33, 0.33], dtype=np.float64)
            prof["shanten_probs"] = {
                "0": round(float(sp[0]), 4),
                "1": round(float(sp[1]), 4),
                "2": round(float(sp[2]), 4),
                "3+": round(float(sp[3]), 4),
            }
        if not won and opp_fan_raw is not None:
            fp = np.maximum(0.0, opp_fan_raw[rel_idx].astype(np.float64)).copy()
            f_tot = float(fp.sum())
            if f_tot > 1e-9:
                fp /= f_tot
                prof["fan_probs"] = {
                    "1": round(float(fp[0]), 4),
                    "2": round(float(fp[1]), 4),
                    "3": round(float(fp[2]), 4),
                    "4+": round(float(fp[3]), 4),
                }
                prof["expected_fan_if_tenpai"] = round(
                    float(fp[0] * 1.0 + fp[1] * 2.0 + fp[2] * 3.0 + fp[3] * 4.0), 2
                )
        if not won and not is_unready and opp_dealin_raw is not None:
            wait_rows: list[dict[str, Any]] = []
            for ti in range(27):
                s_code = SUIT_CODES[ti // 9]
                if vs_code == s_code or dealin_out[ti] <= 0.0:
                    continue
                p_od = float(np.clip(opp_dealin_raw[rel_idx, ti], 0.0, 1.0))
                if p_od >= 0.04:
                    wait_rows.append({"tile": f"{(ti % 9) + 1}{s_code}", "prob": round(p_od, 4)})
            wait_rows.sort(key=lambda r: r["prob"], reverse=True)
            prof["suspected_waits"] = wait_rows[:5]
        if not won and opp_hand_exp_raw is not None:
            hand_rows: list[dict[str, Any]] = []
            for ti in range(27):
                s_code = SUIT_CODES[ti // 9]
                if unres_by_idx[ti] <= 0 or vs_code == s_code:
                    continue
                exp_c = float(min(unres_by_idx[ti], max(0.0, opp_hand_exp_raw[rel_idx, ti])))
                if exp_c >= 0.35:
                    hand_rows.append({"tile": f"{(ti % 9) + 1}{s_code}", "exp_copies": round(exp_c, 2)})
            hand_rows.sort(key=lambda r: r["exp_copies"], reverse=True)
            prof["suspected_hand_tiles"] = hand_rows[:6]
        opponent_profiles[str(seat)] = prof

    return {
        "dealin_prob": dealin_out,
        "pong_trap_prob": pong_trap_out,
        "big_dealin_prob": big_dealin_out,
        "exact_safe_tiles": exact_safe_tiles,
        "tile_location": loc_out,
        "opp_tenpai": opp_tenpai_out,
        "opp_pure_suit": opp_pure_out,
        "opp_seven_pairs": opp_seven_pairs_out,
        "wall_locks": wall_locks,
        "opponent_profiles": opponent_profiles,
    }


@lru_cache(maxsize=1)
def get_neural_advisor() -> NeuralGen2Advisor:
    return NeuralGen2Advisor()
