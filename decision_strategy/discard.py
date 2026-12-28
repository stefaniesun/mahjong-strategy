"""Preserve calibrated discard ordering, then resolve close alternatives."""

from decision_core.candidates import ActionCandidate
from engine.tiles import parse_tile

# Same window as AssistantPolicy's top-two exploration. It is a review
# heuristic, not a claim that a 0.10 difference is statistically insignificant.
MAX_GAP = 0.10
ENDGAME_ZERO_RISK_GAP = 0.35
ENDGAME_HIGH_RISK_FLOOR = 0.25
TRIPLET_KONG_WALL_COPY_FLOOR = 0.25
TRIPLET_DRAW_TOLERANCE = 0.05
TRIPLET_RISK_TOLERANCE = 0.02
ENDGAME_PONG_TRAP_GAP = 0.80
ENDGAME_PONG_TRAP_FLOOR = 0.50


def discard_rows(
    options: list[dict],
    candidates: list[ActionCandidate],
    *,
    risk_adjustments: dict[int, list[dict]] | None = None,
) -> list[dict]:
    legal = {c.action_id for c in candidates if c.kind == "discard"}
    fields = ("ev_score", "ev_offense", "ev_defense", "ev_fan", "ev_reason",
              "ev_exp_dealin_loss", "ev_push", "ev_push_note", "ev_push_e_big", "ev_push_e_small",
              "shanten_after", "live", "max_fan", "dealin_prob", "p_next", "wall_expected_live")
    # In action_space.v1 discard IDs equal tile indices. Do not sort by score:
    # the legacy flush-push override intentionally promotes a particular row.
    rows = []
    for r in options:
        idx = r["index"]
        if idx not in legal:
            continue
        row = {"action_id": idx, **{k: r[k] for k in fields if k in r}}
        if risk_adjustments and risk_adjustments.get(idx):
            row["risk_adjustments"] = [dict(item) for item in risk_adjustments[idx]]
        rows.append(row)
    return rows


def _exact_endgame_draw_prob(cand: ActionCandidate, expected_wall: list[float]) -> float:
    total = sum(expected_wall)
    if total <= 1e-9:
        return 0.0
    useful = cand.extensions.get("useful_tiles") or ()
    useful_mass = sum(expected_wall[parse_tile(t).index] for t in useful)
    return min(1.0, useful_mass / total)


def _preserve_triplet_candidate(
    rows: list[dict],
    candidates: list[ActionCandidate],
) -> int | None:
    """Return a same-shape alternative that keeps a live concealed triplet.

    A three-of-a-kind has one remaining copy that may become a concealed kong.
    The legacy discard score only sees ordinary useful-tile counts, so it can
    break the triplet for a small one- or two-out gain.  Keep the old ordering
    when the alternative materially worsens shape, speed, or safety.
    """
    if not rows:
        return None
    by_id = {candidate.action_id: candidate for candidate in candidates}
    lead = by_id.get(rows[0].get("action_id"))
    if lead is None or not lead.extensions.get("breaks_concealed_triplet"):
        return None
    expected_wall_copies = float(
        lead.extensions.get("kong_fourth_expected_wall_copies") or 0.0
    )
    if expected_wall_copies < TRIPLET_KONG_WALL_COPY_FLOOR:
        return None
    lead_shape = lead.hand_shape
    lead_draw = lead.future.wall_draw_probability
    lead_risk = lead.defense.multi_ron_probability
    for row in rows[1:]:
        alternative = by_id.get(row.get("action_id"))
        if alternative is None or alternative.extensions.get("breaks_concealed_triplet"):
            continue
        alt_shape = alternative.hand_shape
        if (
            alt_shape.post_shanten != lead_shape.post_shanten
            or alt_shape.keeps_ting != lead_shape.keeps_ting
        ):
            continue
        alt_draw = alternative.future.wall_draw_probability
        if (
            lead_draw is not None
            and alt_draw is not None
            and alt_draw + TRIPLET_DRAW_TOLERANCE < lead_draw
        ):
            continue
        alt_risk = alternative.defense.multi_ron_probability
        if (
            lead_risk is not None
            and alt_risk is not None
            and alt_risk > lead_risk + TRIPLET_RISK_TOLERANCE
        ):
            continue
        return alternative.action_id
    return None


def select_discard(
    rows: list[dict],
    candidates: list[ActionCandidate],
    *,
    mode: str,
    endgame: dict | None = None,
) -> tuple[int, str]:
    lead = rows[0]
    keep = lead["action_id"]
    triplet_alternative = _preserve_triplet_candidate(rows, candidates)
    if triplet_alternative is not None:
        return triplet_alternative, "preserve_triplet_kong"
    if len(rows) < 2 or lead.get("ev_push"):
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

    # 1) Exact endgame risk rescue:
    #    (a) Exact zero-risk rescue: lead deals in >= 25% while a same-shanten alt has proven 0.0% risk.
    #    (b) Sharp risk reduction: lead deals in >= 45% (e.g. 100% lethal 9T or ~75% 5T) while a
    #        same-shanten alt within ENDGAME_ZERO_RISK_GAP cuts exact deal-in risk by >= 25% (e.g. 2T).
    if has_exact and 0 <= keep < 27:
        dealin_probs = endgame["weighted_dealin_prob"]
        lead_exact_risk = float(dealin_probs[keep])
        same_shape_alts: list[tuple[float, float, int]] = []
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
            ):
                same_shape_alts.append((float(dealin_probs[alt_id]), -float(alt["ev_score"]), alt_id))

        if lead_exact_risk >= ENDGAME_HIGH_RISK_FLOOR:
            for alt_risk, _, alt_id in same_shape_alts:
                if alt_risk == 0.0:
                    return alt_id, "exact_endgame_zero_risk"
        if lead_exact_risk >= 0.45 and same_shape_alts:
            best_risk, _, best_id = min(same_shape_alts)
            if lead_exact_risk - best_risk >= 0.25:
                return best_id, "exact_endgame_risk_reduction"

        # (c) Anti-pong-into-tenpai rescue: when discarding the lead tile lets a proven-unready
        #     opponent pong straight into tenpai (destroying our chajiao collection), switch to a
        #     same-shanten alternative that avoids feeding the pong without increasing deal-in risk.
        pong_probs = endgame.get("pong_into_tenpai_prob")
        if isinstance(pong_probs, list) and len(pong_probs) == 27:
            lead_pong_risk = float(pong_probs[keep])
            if lead_pong_risk >= ENDGAME_PONG_TRAP_FLOOR:
                safe_pong_alts: list[tuple[float, float, float, int]] = []
                for alt in rows[1:]:
                    if round(lead["ev_score"] - alt["ev_score"], 4) > ENDGAME_PONG_TRAP_GAP:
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
                    ):
                        alt_risk = float(dealin_probs[alt_id])
                        alt_pong = float(pong_probs[alt_id])
                        if alt_risk <= lead_exact_risk + 0.02 and (lead_pong_risk - alt_pong) >= 0.40:
                            safe_pong_alts.append((alt_risk, alt_pong, -float(alt["ev_score"]), alt_id))
                if safe_pong_alts:
                    _, _, _, best_id = min(safe_pong_alts)
                    return best_id, "exact_endgame_avoid_pong_tenpai"

        # (d) Dead-wait exact safety rescue: when lead keeps tenpai ONLY on dead waits (0% exact
        #     wall draw probability) — i.e., purely holding tenpai to avoid chajiao — pick the
        #     safest same-shanten dead-wait tenpai alternative within ENDGAME_ZERO_RISK_GAP.
        exp_wall = endgame["expected_wall_copies"]
        if a.keeps_ting and _exact_endgame_draw_prob(first, exp_wall) == 0.0:
            pong_list = endgame.get("pong_into_tenpai_prob")
            has_pong = isinstance(pong_list, list) and len(pong_list) == 27
            lead_pong = float(pong_list[keep]) if has_pong else 0.0
            dead_alts: list[tuple[float, float, float, int]] = []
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
                    and b.keeps_ting
                    and lead["shanten_after"] == alt["shanten_after"]
                    and _exact_endgame_draw_prob(second, exp_wall) == 0.0
                ):
                    alt_risk = float(dealin_probs[alt_id])
                    alt_pong = float(pong_list[alt_id]) if has_pong else 0.0
                    if alt_pong <= lead_pong + 1e-6 and (lead_exact_risk - alt_risk) >= 0.02:
                        dead_alts.append((alt_risk, alt_pong, -float(alt["ev_score"]), alt_id))
            if dead_alts:
                _, _, _, best_id = min(dead_alts)
                return best_id, "exact_endgame_dead_wait_safety"

    # (e) Conditional suspected pure-suit pong-trap avoidance:
    #     Even when an opponent's void_suit alone didn't lock them to pure suit S, if their public
    #     river & melds strongly indicate pure suit S (confidence >= 0.80) AND under pure suit S they
    #     are 0% tenpai while `lead` feeds a pong directly into tenpai (>= 75%), avoid the trap!
    if isinstance(endgame, dict) and 0 <= keep < 27:
        pure_scenarios = endgame.get("pure_suit_scenarios") or ()
        cond_pong = [0.0] * 27
        for sc in pure_scenarios:
            if (
                sc.get("pure_suit_status") == "pure_unready"
                and float(sc.get("pure_confidence", 0.0)) >= 0.80
                and isinstance(sc.get("pong_into_tenpai_prob"), list)
                and len(sc["pong_into_tenpai_prob"]) == 27
            ):
                for ti, pv in enumerate(sc["pong_into_tenpai_prob"]):
                    if float(pv) > cond_pong[ti]:
                        cond_pong[ti] = float(pv)
        lead_cond_pong = cond_pong[keep]
        if lead_cond_pong >= 0.75:
            dealin_vec = endgame.get("weighted_dealin_prob") if has_exact else None
            lead_r = float(dealin_vec[keep]) if dealin_vec is not None else float(first.defense.multi_ron_probability or 0.0)
            cond_alts: list[tuple[float, float, float, int]] = []
            for alt in rows[1:]:
                if round(lead["ev_score"] - alt["ev_score"], 4) > ENDGAME_PONG_TRAP_GAP:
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
                ):
                    alt_r = float(dealin_vec[alt_id]) if dealin_vec is not None else float(second.defense.multi_ron_probability or 0.0)
                    alt_cp = cond_pong[alt_id]
                    if alt_r <= lead_r + 0.02 and alt_cp <= 0.10:
                        cond_alts.append((alt_r, alt_cp, -float(alt["ev_score"]), alt_id))
            if cond_alts:
                _, _, _, best_id = min(cond_alts)
                return best_id, "pure_suit_avoid_pong_tenpai"

    # (f) Isolated / suspected pure-suit high-fan deal-in rescue when full 3-seat enumeration hit budget:
    if isinstance(endgame, dict) and not has_exact and 0 <= keep < 27:
        bomb_risk = [0.0] * 27
        iso_suit_map = {"W": 0, "T": 1, "B": 2}
        isolated_bomb_suits: set[int] = set()
        for src_list in (endgame.get("isolated_suits") or (), endgame.get("pure_suit_scenarios") or ()):
            for sc in src_list:
                if int(sc.get("pure_suit_max_fan", 0)) < 3:
                    continue
                # For suspected pure suit (non-isolated), require strong confidence >= 0.80
                if "pure_confidence" in sc and float(sc.get("pure_confidence", 0.0)) < 0.80:
                    continue
                if "pure_confidence" not in sc and sc.get("suit") in iso_suit_map:
                    isolated_bomb_suits.add(iso_suit_map[sc["suit"]])
                for code, p_val in (sc.get("pure_suit_dealin_prob") or {}).items():
                    ti = parse_tile(code).index
                    if float(p_val) > bomb_risk[ti]:
                        bomb_risk[ti] = float(p_val)
        lead_bomb = bomb_risk[keep]
        if lead_bomb >= 0.50:
            lead_heur = float(first.defense.multi_ron_probability or 0.0)
            safe_bomb_alts: list[tuple[float, float, float, int]] = []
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
                    and (b.useful_live_count or 0) >= (a.useful_live_count or 0)
                    and alt["ev_fan"] >= lead["ev_fan"]
                ):
                    alt_heur = float(second.defense.multi_ron_probability or 0.0)
                    alt_bomb = bomb_risk[alt_id]
                    # When both lead and alt belong to the exact same isolated suit (all other
                    # live opponents are void in it), exact conservation supersedes heuristic risk.
                    same_isolated_suit = (keep // 9) in isolated_bomb_suits and (alt_id // 9) == (keep // 9)
                    if alt_bomb <= 0.10 and (same_isolated_suit or alt_heur <= lead_heur + 0.03):
                        safe_bomb_alts.append((alt_bomb, alt_heur, -float(alt["ev_score"]), alt_id))
            if safe_bomb_alts:
                _, _, _, best_id = min(safe_bomb_alts)
                return best_id, "isolated_pure_suit_defense"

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
        pong_probs = endgame.get("pong_into_tenpai_prob")
        pong_a = float(pong_probs[keep]) if isinstance(pong_probs, list) and len(pong_probs) == 27 else 0.0
        pong_b = float(pong_probs[second.action_id]) if isinstance(pong_probs, list) and len(pong_probs) == 27 else 0.0
        risk_a, risk_b = float(dealin_probs[keep]), float(dealin_probs[second.action_id])
        draw_a = _exact_endgame_draw_prob(first, exp_wall)
        draw_b = _exact_endgame_draw_prob(second, exp_wall)
        safer = round(risk_b, 4) < round(risk_a, 4) or round(pong_b, 4) < round(pong_a, 4)
        faster = round(draw_b, 4) > round(draw_a, 4)
        # Strict Pareto dominance: equal-or-better on ALL exact endgame axes (speed, deal-in, pong-trap)
        # with at least one strict improvement dominates regardless of attack/defense mode!
        if (safer or faster) and risk_b <= risk_a and pong_b <= pong_a and draw_b >= draw_a:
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
