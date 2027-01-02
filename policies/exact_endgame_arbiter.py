"""Exact Endgame Arbitrator (`wall <= 12`) overlaying `TileSeqPolicy` (V7 / V8 / Gen5).

Unlike midgame determinized Monte Carlo rollouts (which suffer from imperfect-information
strategy-fusion / sampling bias), this module activates ONLY in the late endgame
(`len(state.wall) <= max_wall`, default 12) when `enumerate_endgame` achieves
`status == "complete"` — i.e., 100% of mathematically legal joint opponent hands and
remaining wall configurations have been exhaustively enumerated strictly from public info.

Zero information leakage:
- Reads only `build_decision_snapshot(state, actor, public_events=...)` and `enumerate_endgame(snap.public)`.
- Never accesses opponent concealed hands, wall order, hidden mid-hand win payouts, or `passed_hu_lock`.
- Applies conservative dominance & high-cost safety rescues so strong neural intuition is only
  overridden when exact combinatorial math proves a large expected-value win.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Sequence

from decision_core.build import build_decision_snapshot
from decision_core.types import PublicEvent
from decision_strategy.endgame import enumerate_endgame
from engine.actions import Action
from engine.tiles import parse_tile, tile_to_str
import torch
from play.ai import DEFAULT_V7_PPO
from play.session import action_to_dict
from policies.base_policy import BasePolicy
from policies.tile_seq_policy import (
    TileSeqPolicy,
    encode_v7_from_game,
    encode_v8_from_game,
    engine_action_to_index,
)
from state.action_space import action_to_index


@dataclass(frozen=True)
class EndgameArbiterConfig:
    max_wall: int = 12
    # (1) Zero-wall-out / Haidi (`wall == 0` or both lead & alt have 0 exact wall outs):
    #     pure safety dominance among same-shanten discards.
    dead_wait_min_cost_save: float = 0.25
    dead_wait_min_prob_save: float = 0.18
    # (2) Live-wait lethal deal-in rescue: override high-cost neural discard with same-shanten
    #     near-zero-risk alternative when expected deal-in cost saved clearly exceeds wall-out sacrifice.
    high_cost_floor: float = 0.85
    high_prob_floor: float = 0.35
    alt_max_cost: float = 0.10
    alt_max_prob: float = 0.04
    max_wall_out_sacrifice: float = 0.45
    min_net_cost_advantage: float = 0.55
    # (3) Anti-pong-into-tenpai rescue against proven-unready opponents (preserves guaranteed chajiao).
    pong_trap_floor: float = 0.55
    pong_trap_alt_max: float = 0.08
    pong_trap_max_out_loss: float = 0.35
    # (4) Added-kong rob-kong veto & Haidi pong zimo-denial rescue.
    rob_kong_veto_prob: float = 0.35
    deny_zimo_prob_floor: float = 0.50
    deny_zimo_min_delta_ev: float = 0.55


def _recorder_to_public_events(recorder: Any) -> list[PublicEvent]:
    if recorder is None or not hasattr(recorder, "events"):
        return []
    kong_inc = getattr(recorder, "kong_income", None) or {}
    out: list[PublicEvent] = []
    for seq, ev in enumerate(recorder.events):
        kind = ev["type"]
        mode = ("tsumogiri" if ev.get("tsumogiri") else "tedashi") if kind == "discard" else None
        out.append(
            PublicEvent(
                kind={"self_win": "self_draw", "rob_kong_win": "rob_kong"}.get(kind, kind),
                player_id=ev["seat"],
                sequence=seq,
                mode=mode,
                from_player=ev.get("from"),
                tile=ev.get("tile"),
                kong_kind=ev.get("kong_kind"),
                kong_income=kong_inc.get((ev["seat"], ev.get("tile"))) if kind == "kong" else None,
            )
        )
    return out


def _cand_get(c: Any, attr: str, default: Any = None) -> Any:
    return c.get(attr, default) if isinstance(c, dict) else getattr(c, attr, default)


def _cand_shape(c: Any) -> tuple[int | None, bool]:
    hs = _cand_get(c, "hand_shape")
    if hs is None:
        return None, False
    if isinstance(hs, dict):
        return hs.get("post_shanten"), bool(hs.get("keeps_ting"))
    return getattr(hs, "post_shanten", None), bool(getattr(hs, "keeps_ting", False))


def _exact_useful_wall_copies(cand: Any, expected_wall: Sequence[float]) -> float:
    ext = _cand_get(cand, "extensions") or {}
    useful = ext.get("useful_tiles") or ()
    return float(sum(float(expected_wall[parse_tile(t).index]) for t in useful))


def arbitrate_with_exact_endgame(
    *,
    lead_action_id: int,
    action_probs: dict[str, float],
    candidates: Sequence[Any],
    endgame: dict[str, Any] | None,
    wall_count: int,
    cfg: EndgameArbiterConfig = EndgameArbiterConfig(),
) -> tuple[int, str | None, dict[str, Any] | None]:
    """Pure function: given neural `lead_action_id`, legal `ActionCandidate`s (or dicts), and `endgame` dict,
    returns `(chosen_action_id, override_reason_or_None, detail_dict_or_None)`.

    Safe to call from both `ExactEndgameNeuralPolicy` and `decision_review.neural_advisor`.
    """
    if (
        not isinstance(endgame, dict)
        or endgame.get("status") != "complete"
        or wall_count > cfg.max_wall
    ):
        return lead_action_id, None, None

    legal_cands = [c for c in candidates if _cand_get(c, "legal", True)]
    if len(legal_cands) <= 1:
        return lead_action_id, None, None

    by_id = {int(_cand_get(c, "action_id")): c for c in legal_cands}
    lead = by_id.get(lead_action_id)
    if lead is None:
        return lead_action_id, None, None

    def _ckind(c: Any) -> str:
        act = _cand_get(c, "action")
        return str(act.get("kind")) if isinstance(act, dict) else str(_cand_get(c, "kind"))

    lead_kind = _ckind(lead)
    # Never interfere with win / self_win / rob_kong_win decisions
    if lead_kind in {"win", "self_win", "rob_kong_win"}:
        return lead_action_id, None, None
    if any(_ckind(c) in {"win", "self_win", "rob_kong_win"} for c in legal_cands):
        return lead_action_id, None, None

    # 1. Veto Added Kong when exact enumeration proves high rob-kong danger
    if lead_kind == "kong":
        act_dict = _cand_get(lead, "action")
        act_dict = act_dict if isinstance(act_dict, dict) else {}
        k_kind = str(act_dict.get("kong_kind", ""))
        k_tile = str(act_dict.get("tile", ""))
        kl = (endgame.get("kong_lookahead") or {}).get(f"{k_kind}:{k_tile}")
        if k_kind == "added" and isinstance(kl, dict):
            rob_p = float(kl.get("rob_kong_prob", 0.0))
            if rob_p >= cfg.rob_kong_veto_prob:
                discards = [c for c in legal_cands if _ckind(c) == "discard"]
                if discards:
                    dealin_cost = endgame.get("expected_dealin_cost") or [0.0] * 27
                    best_d = max(
                        discards,
                        key=lambda c: (
                            float(action_probs.get(str(_cand_get(c, "action_id")), 0.0))
                            - 0.25 * float(dealin_cost[int(_cand_get(c, "action_id"))] if 0 <= int(_cand_get(c, "action_id")) < 27 else 0.0)
                        ),
                    )
                    bid = int(_cand_get(best_d, "action_id"))
                    return (
                        bid,
                        "exact_rob_kong_veto",
                        {"rob_kong_prob": round(rob_p, 4), "from": lead_action_id, "to": bid},
                    )
        return lead_action_id, None, None

    # 2. Haidi / near-haidi Pong rescue to deny opponent high-prob zimo
    if lead_kind == "pass" and wall_count <= 4:
        pong_cand = next((c for c in legal_cands if _ckind(c) == "pong"), None)
        pl = endgame.get("pong_lookahead")
        if pong_cand is not None and isinstance(pl, dict):
            zimo_p = float(endgame.get("next_draw_zimo_prob") or 0.0)
            imm_dealin = float(pl.get("best_discard_dealin_prob", 1.0))
            keeps_tenpai = bool(pl.get("best_discard_keeps_tenpai"))
            delta_ev = float(pl.get("delta_ev", 0.0))
            if (
                zimo_p >= cfg.deny_zimo_prob_floor
                and keeps_tenpai
                and imm_dealin == 0.0
                and delta_ev >= cfg.deny_zimo_min_delta_ev
            ):
                return (
                    int(_cand_get(pong_cand, "action_id")),
                    "exact_deny_zimo_pong",
                    {"next_draw_zimo_prob": round(zimo_p, 4), "delta_ev": round(delta_ev, 4)},
                )
        return lead_action_id, None, None

    # 3. Discard-phase exact combinatorial safety & anti-pong-trap arbitration
    if lead_kind != "discard" or not (0 <= lead_action_id < 27):
        return lead_action_id, None, None

    dealin_prob = endgame.get("weighted_dealin_prob")
    dealin_cost = endgame.get("expected_dealin_cost")
    exp_wall = endgame.get("expected_wall_copies")
    if not (
        isinstance(dealin_prob, list)
        and len(dealin_prob) == 27
        and isinstance(dealin_cost, list)
        and len(dealin_cost) == 27
        and isinstance(exp_wall, list)
        and len(exp_wall) == 27
    ):
        return lead_action_id, None, None

    pong_list = endgame.get("pong_into_tenpai_prob")
    has_pong = isinstance(pong_list, list) and len(pong_list) == 27

    lead_sh, lead_ting = _cand_shape(lead)
    if lead_sh is None:
        return lead_action_id, None, None

    lead_prob = float(dealin_prob[lead_action_id])
    lead_cost = float(dealin_cost[lead_action_id])
    lead_pong = float(pong_list[lead_action_id]) if has_pong else 0.0
    lead_outs = 0.0 if wall_count == 0 else _exact_useful_wall_copies(lead, exp_wall)

    same_sh_alts = []
    for c in legal_cands:
        cid = int(_cand_get(c, "action_id"))
        if cid == lead_action_id or _ckind(c) != "discard" or not (0 <= cid < 27):
            continue
        csh, cting = _cand_shape(c)
        if csh == lead_sh and cting == lead_ting:
            same_sh_alts.append(c)
    if not same_sh_alts:
        return lead_action_id, None, None

    # (3a) Haidi (`wall == 0`) or Zero-Wall-Out Tenpai Hold (`lead_outs == 0`)
    if wall_count == 0 or lead_outs <= 1e-6:
        best_alt = None
        best_key = None
        for alt in same_sh_alts:
            aid = int(_cand_get(alt, "action_id"))
            a_prob = float(dealin_prob[aid])
            a_cost = float(dealin_cost[aid])
            a_pong = float(pong_list[aid]) if has_pong else 0.0
            a_outs = 0.0 if wall_count == 0 else _exact_useful_wall_copies(alt, exp_wall)
            if a_pong > lead_pong + 0.05:
                continue
            if (lead_cost - a_cost) >= cfg.dead_wait_min_cost_save or (lead_prob - a_prob) >= cfg.dead_wait_min_prob_save:
                key = (
                    round(a_cost, 4),
                    round(a_prob, 4),
                    round(a_pong, 4),
                    -round(a_outs, 4),
                    -float(action_probs.get(str(aid), 0.0)),
                )
                if best_key is None or key < best_key:
                    best_key = key
                    best_alt = alt
        if best_alt is not None:
            aid = int(_cand_get(best_alt, "action_id"))
            return (
                aid,
                "exact_zero_out_safety",
                {
                    "lead_prob": round(lead_prob, 4),
                    "lead_cost": round(lead_cost, 4),
                    "alt_prob": round(float(dealin_prob[aid]), 4),
                    "alt_cost": round(float(dealin_cost[aid]), 4),
                },
            )

    # (3b) High-cost / lethal deal-in rescue when same-shanten near-zero-risk discard exists
    if lead_cost >= cfg.high_cost_floor or lead_prob >= cfg.high_prob_floor:
        best_alt = None
        best_gain = 0.0
        draws_left = max(0.0, float(wall_count) / 4.0)
        out_val_weight = min(1.10, 0.35 + 0.25 * draws_left)
        for alt in same_sh_alts:
            aid = int(_cand_get(alt, "action_id"))
            a_prob = float(dealin_prob[aid])
            a_cost = float(dealin_cost[aid])
            a_pong = float(pong_list[aid]) if has_pong else 0.0
            if a_cost > cfg.alt_max_cost or a_prob > cfg.alt_max_prob:
                continue
            if a_pong > max(0.15, lead_pong + 0.05):
                continue
            a_outs = _exact_useful_wall_copies(alt, exp_wall)
            out_loss = max(0.0, lead_outs - a_outs)
            if out_loss > cfg.max_wall_out_sacrifice:
                continue
            net_gain = (lead_cost - a_cost) - out_val_weight * out_loss
            if net_gain >= cfg.min_net_cost_advantage and net_gain > best_gain:
                best_gain = net_gain
                best_alt = alt
        if best_alt is not None:
            aid = int(_cand_get(best_alt, "action_id"))
            return (
                aid,
                "exact_lethal_dealin_rescue",
                {
                    "lead_prob": round(lead_prob, 4),
                    "lead_cost": round(lead_cost, 4),
                    "alt_prob": round(float(dealin_prob[aid]), 4),
                    "alt_cost": round(float(dealin_cost[aid]), 4),
                    "net_ev_gain": round(best_gain, 4),
                },
            )

    # (3c) Anti-pong-into-tenpai rescue against proven-unready opponents
    if has_pong and lead_pong >= cfg.pong_trap_floor:
        best_alt = None
        best_key = None
        for alt in same_sh_alts:
            aid = int(_cand_get(alt, "action_id"))
            a_prob = float(dealin_prob[aid])
            a_cost = float(dealin_cost[aid])
            a_pong = float(pong_list[aid])
            a_outs = _exact_useful_wall_copies(alt, exp_wall)
            if a_pong > cfg.pong_trap_alt_max:
                continue
            if a_cost > lead_cost + 0.05 or a_prob > lead_prob + 0.02:
                continue
            if (lead_outs - a_outs) > cfg.pong_trap_max_out_loss:
                continue
            key = (
                round(a_cost, 4),
                round(a_pong, 4),
                -round(a_outs, 4),
                -float(action_probs.get(str(aid), 0.0)),
            )
            if best_key is None or key < best_key:
                best_key = key
                best_alt = alt
        if best_alt is not None:
            aid = int(_cand_get(best_alt, "action_id"))
            return (
                aid,
                "exact_avoid_pong_trap",
                {
                    "lead_pong_trap": round(lead_pong, 4),
                    "alt_pong_trap": round(float(pong_list[aid]), 4),
                },
            )

    return lead_action_id, None, None


ARBITER_REASON_IDS: dict[str, int] = {
    "exact_zero_out_safety": 1,
    "exact_lethal_dealin_rescue": 2,
    "exact_avoid_pong_trap": 3,
    "exact_rob_kong_veto": 4,
    "exact_deny_zimo_pong": 5,
}
ARBITER_ID_TO_REASON: dict[int, str] = {v: k for k, v in ARBITER_REASON_IDS.items()}


class ExactEndgameNeuralPolicy(BasePolicy):
    """Wraps `TileSeqPolicy` with zero-sampling-error `wall <= 12` exact endgame arbitration."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_V7_PPO,
        *,
        device: str = "cpu",
        config: EndgameArbiterConfig = EndgameArbiterConfig(),
    ) -> None:
        self.base = TileSeqPolicy(checkpoint_path, device=device, stochastic=False)
        self.config = config
        self.last_override: dict[str, Any] | None = None
        self.last_diag: dict[str, Any] | None = None

    @property
    def meta(self) -> dict[str, Any]:
        return self.base.meta

    def choose_action(self, protocol_state, legal_mask: Sequence[bool]):
        return self.base.choose_action(protocol_state, legal_mask)

    def choose_from_game(
        self,
        engine_state: Any,
        recorder: Any,
        actor: int,
        legal_actions: Sequence[Action],
    ) -> Action:
        self.last_override = None
        self.last_diag = None
        actions = list(legal_actions)
        if not actions:
            raise ValueError("ExactEndgameNeuralPolicy received empty legal_actions")
        if len(actions) == 1:
            return actions[0]

        # Single neural forward pass for both top-1 pick and tie-breaking priors
        enc_fn = encode_v8_from_game if self.base.is_v8 else encode_v7_from_game
        tensors = enc_fn(engine_state, recorder, actor, actions)
        logits, _val = self.base._infer_tensors(*tensors)
        lead_idx = int(torch.argmax(logits).item())
        lead_act = next((a for a in actions if engine_action_to_index(a) == lead_idx), actions[0])

        if engine_state.phase != "play" or len(engine_state.wall) > self.config.max_wall:
            return lead_act

        lead_kind = lead_act.kind.value
        if lead_kind in {"win", "self_win", "rob_kong_win"}:
            return lead_act

        # Deduplicate legal actions by 637-action ID
        by_id: dict[int, Action] = {}
        uniq_actions: list[Action] = []
        for a in actions:
            aid = action_to_index(action_to_dict(a))
            if aid not in by_id:
                by_id[aid] = a
                uniq_actions.append(a)
        if len(uniq_actions) <= 1:
            return lead_act

        lead_id = action_to_index(action_to_dict(lead_act))
        t_enum0 = time.perf_counter()
        snap = build_decision_snapshot(
            engine_state,
            actor,
            legal_actions=uniq_actions,
            public_events=_recorder_to_public_events(recorder),
        )
        endgame = enumerate_endgame(snap.public)
        enum_ms = (time.perf_counter() - t_enum0) * 1000.0
        st_str = str(endgame.get("status", "incomplete"))
        self.last_diag = {
            "enum_status": st_str,
            "enum_status_code": 1 if st_str == "complete" else 2,
            "enum_ms": round(enum_ms, 3),
            "raw_action_id": lead_id,
            "chosen_action_id": lead_id,
            "overridden": False,
            "reason": None,
            "reason_id": 0,
        }
        if st_str != "complete":
            return lead_act

        probs_np = torch.softmax(logits, dim=-1).cpu().numpy()
        action_probs = {
            str(aid): float(probs_np[engine_action_to_index(act)])
            for aid, act in by_id.items()
        }
        cands = snap.candidates["table"].candidates
        chosen_id, reason, detail = arbitrate_with_exact_endgame(
            lead_action_id=lead_id,
            action_probs=action_probs,
            candidates=cands,
            endgame=endgame,
            wall_count=len(engine_state.wall),
            cfg=self.config,
        )
        if reason is not None and chosen_id in by_id and chosen_id != lead_id:
            rsn_id = ARBITER_REASON_IDS.get(reason, 0)
            self.last_override = {
                "from": lead_id,
                "to": chosen_id,
                "reason": reason,
                "reason_id": rsn_id,
                "detail": detail,
                "enum_ms": round(enum_ms, 3),
            }
            self.last_diag.update(
                chosen_action_id=chosen_id,
                overridden=True,
                reason=reason,
                reason_id=rsn_id,
            )
            return by_id[chosen_id]
        return lead_act
