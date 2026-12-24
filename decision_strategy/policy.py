"""Compose phase evaluators. No game, opponent policy, recorder or truth access."""

from __future__ import annotations

from decision_core.contract import decision_contract_v1
from decision_core.opening_assist import compare_openings
from decision_core.types import DecisionSnapshot
from decision_strategy.discard import MAX_GAP, discard_rows, select_discard
from decision_strategy.endgame import enumerate_endgame
from decision_strategy.opening import opening_scores
from decision_strategy.projection import assistant_view
from decision_strategy.tactics import PlayAnalysis, win_choice


def recommend(
    snapshot: DecisionSnapshot,
    *,
    openings: list[dict] | None = None,
    endgame: dict | None = None,
) -> dict:
    """Return versioned decisions and evidence keyed by legal action ID.

    The optional precomputed opening comparison only supplies the simple
    reference. Neither it nor the simple discard ranking selects the action.
    """
    decision_contract_v1().assert_compatible_with(snapshot.contract)
    legal = {c.action_id: c for c in snapshot.candidates["table"].candidates if c.legal}
    candidates = list(legal.values())
    result = {
        "version": "strategy.v1", "source": "none", "recommended_action_ids": [],
        "legacy_action_id": None, "simple_action_id": None, "disagreement": False,
        "opening_scores": [], "discards": [], "tactics": [], "arbitration": None,
    }
    if not legal:
        return result
    state = assistant_view(snapshot.public)
    assist = snapshot.derived["big_hand_assist"]
    opening = state.phase in {"swap_three", "declare_void"}
    if opening:
        simple = compare_openings(snapshot) if openings is None else openings
        simple_ids = [r["action_id"] for r in simple]
    else:
        simple_ids = assist.recommended_action_ids
    result["simple_action_id"] = next((i for i in simple_ids if i in legal), None)

    def finish(source, legacy, ids=None):
        picks = [legacy] if ids is None else ids
        if legacy not in legal or not picks or any(i not in legal for i in picks):
            raise ValueError("strategy returned an illegal action")
        result.update(source=source, legacy_action_id=legacy, recommended_action_ids=picks,
                      disagreement=picks[0] != legacy)
        return result

    if opening:
        scores = opening_scores(state, candidates)
        result["opening_scores"] = scores
        source = "swap_v2" if state.phase == "swap_three" else "void_v3"
        return finish(source, scores[0]["action_id"], [r["action_id"] for r in scores[:3]])

    by_kind = {c.kind: c for c in candidates}
    skip = by_kind.get("pass")
    for kind in ("rob_kong_win", "self_win", "win"):
        if kind in by_kind:
            pick, detail = win_choice(state, by_kind[kind], skip)
            result["tactics"].append(detail)
            return finish("win_or_pass", pick)
    if len(candidates) == 1 and skip:
        return finish("forced", skip.action_id)

    analysis = PlayAnalysis(state)
    if endgame is None and state.wall_count is not None and state.wall_count <= 24:
        endgame = enumerate_endgame(snapshot.public)
    # Preserve the engine's legal order for multiple kongs. The table itself
    # is sorted by action ID and may have reordered them.
    if "kong" in by_kind:
        kong_by_tile = {c.action["tile"]: c for c in candidates if c.kind == "kong"}
        kong_lookahead = (
            endgame.get("kong_lookahead", {})
            if isinstance(endgame, dict) and endgame.get("status") == "complete"
            else {}
        )
        recommend_verdict = {"concealed": "建议暗杠", "added": "建议补杠", "exposed": "建议明杠"}
        for action in snapshot.public.legal_actions.value:
            if action["kind"] != "kong" or action["tile"] not in kong_by_tile:
                continue
            kong = kong_by_tile[action["tile"]]
            detail = analysis.kong(kong)
            kong_kind = str(action.get("kong_kind", ""))
            kl = kong_lookahead.get(f"{kong_kind}:{action['tile']}")
            if kl is not None:
                detail["endgame_kong"] = kl
                rob_p = float(kl.get("rob_kong_prob", 0.0))
                zimo_p = float(kl.get("next_draw_zimo_prob", 0.0))
                safe_tenpai_p = float(kl.get("post_kong_safe_tenpai_prob", 0.0))
                win_p = float(kl.get("kong_win_prob", 0.0))
                denies_last = bool(kl.get("denies_last_wall"))
                reasons = list(detail.get("reasons") or [])
                if kong_kind == "added" and rob_p >= 0.25 and detail["verdict"] == "建议补杠":
                    detail["verdict"] = "不建议补杠"
                    detail["endgame_override"] = "rob_kong_guard"
                    detail["summary"] = f"尾局精确枚举：补杠有 {rob_p * 100:.0f}% 抢杠胡风险，放弃补杠。"
                    reasons.append(detail["summary"])
                elif (
                    rob_p <= 0.02
                    and zimo_p >= 0.45
                    and (denies_last or win_p >= 0.25)
                    and safe_tenpai_p >= 0.70
                    and detail["verdict"] not in {"建议明杠", "建议补杠", "建议暗杠"}
                ):
                    detail["verdict"] = recommend_verdict.get(kong_kind, "建议暗杠")
                    detail["endgame_override"] = "deny_zimo"
                    detail["summary"] = (
                        f"尾局精确推演：不杠对手下巡自摸风险 {zimo_p * 100:.0f}%，"
                        f"开杠补摸后 {safe_tenpai_p * 100:.0f}% 安全保听并截杀高危摸牌！"
                    )
                    reasons.append(detail["summary"])
                elif (
                    rob_p == 0.0
                    and safe_tenpai_p >= 0.999
                    and detail.get("before") == 0
                    and detail.get("after", 0) >= 1
                    and detail["verdict"] not in {"建议明杠", "建议补杠", "建议暗杠"}
                ):
                    detail["verdict"] = recommend_verdict.get(kong_kind, "建议暗杠")
                    detail["endgame_override"] = "safe_tenpai_upgrade"
                    detail["summary"] = (
                        f"尾局精确推演：开杠补摸后 100% 安全保听"
                        f"{f'（含 {win_p * 100:.0f}% 杠上开花）' if win_p > 0 else ''}，实际不拆听且白收杠钱。"
                    )
                    reasons.append(detail["summary"])
                detail["reasons"] = reasons
            result["tactics"].append(detail)
            if detail["verdict"] in {"建议明杠", "建议补杠", "建议暗杠"}:
                return finish("kong", kong.action_id)
    if "pong" in by_kind:
        pong = by_kind["pong"]
        detail = analysis.pong(pong)
        pl = (
            endgame.get("pong_lookahead")
            if isinstance(endgame, dict) and endgame.get("status") == "complete"
            else None
        )
        if isinstance(pl, dict) and pl.get("tile") == pong.action.get("tile"):
            detail["endgame_pong"] = pl
            delta_ev = float(pl.get("delta_ev", 0.0))
            imm_dealin = float(pl.get("best_discard_dealin_prob", 1.0))
            keeps_tenpai = bool(pl.get("best_discard_keeps_tenpai"))
            pass_lose = float(pl.get("pass_lose_prob", 0.0))
            pong_lose = float(pl.get("pong_lose_prob", 1.0))
            reasons = list(detail.get("reasons") or [])
            if (
                keeps_tenpai
                and imm_dealin <= 0.02
                and delta_ev >= 0.20
                and pong_lose <= pass_lose + 0.02
                and detail["verdict"] not in {"强烈建议碰", "建议碰", "可碰"}
            ):
                detail["verdict"] = "建议碰"
                detail["endgame_override"] = "endgame_pong_ev"
                detail["best_discard"] = pl["best_discard"]
                detail["discard_risk"] = imm_dealin
                detail["summary"] = (
                    f"尾局精确推演：碰后打 {pl['best_discard']} 点炮风险 {imm_dealin * 100:.0f}%，"
                    f"残局期望 {pl['pong_ev']:+.2f} 胜过牌 {pl['pass_ev']:+.2f}（净胜 {delta_ev:+.2f} 分）！"
                )
                reasons.append(detail["summary"])
            elif (
                detail["verdict"] in {"强烈建议碰", "建议碰", "可碰"}
                and (imm_dealin >= 0.25 or delta_ev <= -1.00)
            ):
                detail["verdict"] = "建议不碰"
                detail["endgame_override"] = "endgame_pong_guard"
                detail["summary"] = (
                    f"尾局精确推演：碰后最优弃牌 {pl['best_discard']} 点炮风险 {imm_dealin * 100:.0f}%，"
                    f"残局期望 {pl['pong_ev']:+.2f} 低于过牌 {pl['pass_ev']:+.2f}，建议不碰。"
                )
                reasons.append(detail["summary"])
            detail["reasons"] = reasons
        result["tactics"].append(detail)
        if detail["verdict"] in {"强烈建议碰", "建议碰", "可碰"}:
            return finish("pong", pong.action_id)
    if skip:
        return finish("pass", skip.action_id)

    rows = discard_rows(analysis.discards(), candidates)
    result["discards"] = rows
    legacy = rows[0]["action_id"]
    own = snapshot.derived["own_hand_structure"]
    eligible = rows
    if own.void_suit and own.void_tile_count:
        eligible = [r for r in rows if legal[r["action_id"]].action["tile"].endswith(own.void_suit)] or rows
        pick, reason = eligible[0]["action_id"], "clear_void"
    else:
        route_ids = [
            action_id for action_id in assist.recommended_action_ids
            if action_id in legal and legal[action_id].kind == "discard"
        ]
        if assist.single_way and assist.recommended_mode == "pursue_big_hand" and route_ids:
            # A high-confidence one-way route constrains the suit first. Once
            # that constraint is satisfied, retain the established discard EV
            # order so a 6-out 1T wait still beats a 3-out 3T wait.
            target = assist.recommended_route[-1] if assist.recommended_route.startswith("pure_suit_") else None
            route_candidates = [
                candidate for candidate in candidates
                if candidate.kind == "discard"
                and (target is None or not str(candidate.action.get("tile", "")).endswith(target))
            ]
            if not route_candidates:
                route_candidates = [candidate for candidate in candidates if candidate.kind == "discard"]
            allowed_ids = {candidate.action_id for candidate in route_candidates}
            eligible = [r for r in rows if r["action_id"] in allowed_ids] or rows
            pick, reason = eligible[0]["action_id"], "single_way_big_hand_wait_priority"
        else:
            pick, reason = select_discard(rows, candidates, mode=assist.recommended_mode, endgame=endgame)
    result["arbitration"] = {
        "reason": reason, "mode": assist.recommended_mode, "max_gap": MAX_GAP,
        "endgame_used": bool(isinstance(endgame, dict) and endgame.get("status") == "complete"),
        "proven_unready_seats": list(endgame.get("proven_unready_seats", [])) if isinstance(endgame, dict) else [],
        "gap": round(rows[0]["ev_score"] - rows[1]["ev_score"], 4) if len(rows) > 1 else None,
    }
    ids = [pick] + [r["action_id"] for r in eligible if r["action_id"] != pick]
    return finish("discard_v2", legacy, ids[:3])
