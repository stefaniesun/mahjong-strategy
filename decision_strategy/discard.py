"""Preserve calibrated discard ordering, then resolve close alternatives."""

from decision_core.candidates import ActionCandidate
from engine.tiles import parse_tile

# Same window as AssistantPolicy's top-two exploration. It is a review
# heuristic, not a claim that a 0.10 difference is statistically insignificant.
MAX_GAP = 0.10
ENDGAME_ZERO_RISK_GAP = 0.35
ENDGAME_HIGH_RISK_FLOOR = 0.25


def discard_rows(options: list[dict], candidates: list[ActionCandidate]) -> list[dict]:
    legal = {c.action_id for c in candidates if c.kind == "discard"}
    fields = ("ev_score", "ev_offense", "ev_defense", "ev_fan", "ev_reason",
              "ev_exp_dealin_loss", "ev_push", "ev_push_note", "ev_push_e_big", "ev_push_e_small",
              "shanten_after", "live", "max_fan", "dealin_prob", "p_next", "wall_expected_live")
    # In action_space.v1 discard IDs equal tile indices. Do not sort by score:
    # the legacy flush-push override intentionally promotes a particular row.
    return [{"action_id": r["index"], **{k: r[k] for k in fields if k in r}}
            for r in options if r["index"] in legal]


def _exact_endgame_draw_prob(cand: ActionCandidate, expected_wall: list[float]) -> float:
    total = sum(expected_wall)
    if total <= 1e-9:
        return 0.0
    useful = cand.extensions.get("useful_tiles") or ()
    useful_mass = sum(expected_wall[parse_tile(t).index] for t in useful)
    return min(1.0, useful_mass / total)


def select_discard(
    rows: list[dict],
    candidates: list[ActionCandidate],
    *,
    mode: str,
    endgame: dict | None = None,
) -> tuple[int, str]:
    lead = rows[0]
    keep = lead["action_id"]
    if len(rows) < 2 or lead.get("ev_push") or mode == "pursue_big_hand":
        return keep, "protected"
    by_id = {c.action_id: c for c in candidates}
    first = by_id[keep]
    a = first.hand_shape

    has_exact = (
        isinstance(endgame, dict)
        and endgame.get("status") == "complete"
        and "weighted_dealin_prob" in endgame
        and "expected_wall_copies" in endgame
    )

    # 1) Exact endgame zero-risk rescue: if mathematical world enumeration proves the
    #    leading discard deals in with >=25% probability while a same-shanten alternative
    #    within ENDGAME_ZERO_RISK_GAP has proven 0.0% deal-in across ALL compatible worlds.
    if has_exact and 0 <= keep < 27:
        dealin_probs = endgame["weighted_dealin_prob"]
        lead_exact_risk = float(dealin_probs[keep])
        if lead_exact_risk >= ENDGAME_HIGH_RISK_FLOOR:
            for alt in rows[1:]:
                if round(lead["ev_score"] - alt["ev_score"], 4) > ENDGAME_ZERO_RISK_GAP:
                    break
                alt_id = alt["action_id"]
                if not (0 <= alt_id < 27):
                    continue
                second = by_id[alt_id]
                b = second.hand_shape
                if (
                    a.post_shanten is not None
                    and a.post_shanten == b.post_shanten
                    and a.keeps_ting == b.keeps_ting
                    and lead["shanten_after"] == alt["shanten_after"]
                    and float(dealin_probs[alt_id]) == 0.0
                ):
                    return alt_id, "exact_endgame_zero_risk"

    alt = rows[1]
    if round(lead["ev_score"] - alt["ev_score"], 4) > MAX_GAP:
        return keep, "ev_gap"
    second = by_id[alt["action_id"]]
    b = second.hand_shape
    if (a.post_shanten is None or a.post_shanten != b.post_shanten or a.keeps_ting != b.keeps_ting
            or lead["shanten_after"] != alt["shanten_after"]
            or (b.useful_live_count or 0) < (a.useful_live_count or 0)
            or alt["ev_fan"] < lead["ev_fan"]
            or (alt.get("max_fan") or 0) < (lead.get("max_fan") or 0)):
        return keep, "shape_or_fan"

    # 2) Exact endgame dominance (replaces heuristic draw/risk when complete enumeration exists)
    if has_exact and 0 <= keep < 27 and 0 <= second.action_id < 27:
        dealin_probs = endgame["weighted_dealin_prob"]
        exp_wall = endgame["expected_wall_copies"]
        risk_a, risk_b = float(dealin_probs[keep]), float(dealin_probs[second.action_id])
        draw_a = _exact_endgame_draw_prob(first, exp_wall)
        draw_b = _exact_endgame_draw_prob(second, exp_wall)
        safer = round(risk_b, 4) < round(risk_a, 4)
        faster = round(draw_b, 4) > round(draw_a, 4)
        improves = safer if mode == "defense" else faster if mode in {"attack", "switch_fast_win"} else safer or faster
        if improves and risk_b <= risk_a and draw_b >= draw_a:
            return second.action_id, "exact_endgame_dominance"
        return keep, "no_dominance"

    draw_a, draw_b = first.future.wall_draw_probability, second.future.wall_draw_probability
    risk_a, risk_b = first.defense.multi_ron_probability, second.defense.multi_ron_probability
    if None in (draw_a, draw_b, risk_a, risk_b):
        return keep, "unknown"
    # No exchange rate between two uncalibrated probabilities and legacy EV.
    # Require a strict improvement at UI precision, with no opposite movement.
    safer = round(risk_b, 4) < round(risk_a, 4)
    faster = round(draw_b, 4) > round(draw_a, 4)
    improves = safer if mode == "defense" else faster if mode in {"attack", "switch_fast_win"} else safer or faster
    if improves and risk_b <= risk_a and draw_b >= draw_a:
        return second.action_id, "core_dominance"
    return keep, "no_dominance"
