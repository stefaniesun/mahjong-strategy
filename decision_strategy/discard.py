"""Preserve calibrated discard ordering, then resolve close alternatives."""

from decision_core.candidates import ActionCandidate

# Same window as AssistantPolicy's top-two exploration. It is a review
# heuristic, not a claim that a 0.10 difference is statistically insignificant.
MAX_GAP = 0.10


def discard_rows(options: list[dict], candidates: list[ActionCandidate]) -> list[dict]:
    legal = {c.action_id for c in candidates if c.kind == "discard"}
    fields = ("ev_score", "ev_offense", "ev_defense", "ev_fan", "ev_reason",
              "ev_exp_dealin_loss", "ev_push", "ev_push_note", "ev_push_e_big", "ev_push_e_small",
              "shanten_after", "live", "max_fan", "dealin_prob", "p_next", "wall_expected_live")
    # In action_space.v1 discard IDs equal tile indices. Do not sort by score:
    # the legacy flush-push override intentionally promotes a particular row.
    return [{"action_id": r["index"], **{k: r[k] for k in fields if k in r}}
            for r in options if r["index"] in legal]


def select_discard(rows: list[dict], candidates: list[ActionCandidate], *, mode: str) -> tuple[int, str]:
    lead = rows[0]
    keep = lead["action_id"]
    if len(rows) < 2 or lead.get("ev_push") or mode == "pursue_big_hand":
        return keep, "protected"
    alt = rows[1]
    if round(lead["ev_score"] - alt["ev_score"], 4) > MAX_GAP:
        return keep, "ev_gap"
    by_id = {c.action_id: c for c in candidates}
    first, second = by_id[keep], by_id[alt["action_id"]]
    a, b = first.hand_shape, second.hand_shape
    if (a.post_shanten is None or a.post_shanten != b.post_shanten or a.keeps_ting != b.keeps_ting
            or lead["shanten_after"] != alt["shanten_after"]
            or (b.useful_live_count or 0) < (a.useful_live_count or 0)
            or alt["ev_fan"] < lead["ev_fan"]
            or (alt.get("max_fan") or 0) < (lead.get("max_fan") or 0)):
        return keep, "shape_or_fan"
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
