"""总入口:对一个决策点生成完整辅助报告。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from assistant.alerts import build_alerts
from assistant.counting import (
    TileCounts,
    breakdown_text,
    compute_counts,
    conservation_errors,
    run_blockers,
    run_capability,
    seen_breakdown,
)
from assistant.danger import analyze_danger, estimate_wall_expected, random_pool
from assistant.endgame_enum import enumerate_endgame_opponents
from assistant.known_holdings import floor_text, swap_floors
from assistant.opening import analyze_opening, swap_tracking
from assistant.opponent_read import OpponentRead, read_all_opponents
from assistant.opp_waits import opponent_wait_tables
from assistant.own_hand import analyze_own_hand
from assistant.report import Finding, certain, counted, probable
from assistant.state import AssistantState
from assistant.tiles import label, seat_name, tidx
from assistant.winner_inference import (
    ENUM_LIMIT,
    STATUS_COMPLETE,
    STATUS_NO_CANDIDATE,
    STATUS_TOO_MANY,
    WinnerInference,
    infer_winners,
)


@dataclass
class Report:
    state: AssistantState
    errors: list[str]
    counts: TileCounts | None = None
    winners: list[WinnerInference] = field(default_factory=list)
    danger_rows: list[dict] = field(default_factory=list)
    opponent_reads: list[dict] = field(default_factory=list)
    own_info: dict | None = None
    opening_info: dict | None = None
    remaining_rows: list[dict] = field(default_factory=list)
    suit_inference: list[dict] = field(default_factory=list)
    endgame_enums: list[dict] = field(default_factory=list)
    opp_waits: list[dict] = field(default_factory=list)
    sections: dict[str, list[Finding]] = field(default_factory=dict)
    winner_items: list[dict] = field(default_factory=list)
    elapsed_ms: float = 0.0

    @property
    def flags(self) -> dict[str, Any]:
        info = self.own_info or {}
        return {
            "tie": info.get("tie") or [],
            "conflict": info.get("conflict"),
            "defense_conflict": info.get("defense_conflict"),
        }

    def all_findings(self) -> list[Finding]:
        return [finding for findings in self.sections.values() for finding in findings]

    def to_dict(self) -> dict[str, Any]:
        state = self.state
        return {
            "meta": {
                "perspective": state.perspective,
                "phase": state.phase,
                "wall_count": state.wall_count,
                "current_player": state.current_player,
            },
            "errors": list(self.errors),
            "sections": {name: [f.to_dict() for f in findings] for name, findings in self.sections.items()},
            "own_info": self.own_info,
            "opening_info": self.opening_info,
            "danger_rows": self.danger_rows,
            "opponent_reads": self.opponent_reads,
            "winners": self.winner_items,
            "remaining": self.remaining_rows,
            "suit_inference": self.suit_inference,
            "endgame_enums": self.endgame_enums,
            "opp_waits": self.opp_waits,
            "flags": self.flags,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


def _hand_text(vec) -> str:
    return " ".join(label(i) + (f"×{int(c)}" if c > 1 else "") for i, c in enumerate(vec) if c)


def _remaining_section(
    state: AssistantState,
    counts: TileCounts,
    winners: list[WinnerInference],
    floors: dict | None = None,
    opp_reads: dict[int, OpponentRead] | None = None,
    endgame_enums: dict | None = None,
) -> tuple[list[dict], list[dict], list[Finding]]:
    from assistant.tiles import SUIT_ORDER, suit_label

    breakdown = seen_breakdown(state)
    pool, pool_total = random_pool(counts, winners, floors)
    wall_exp, winner_exp, active_opp_exp = estimate_wall_expected(state, counts, winners, floors, opp_reads=opp_reads, endgame_enums=endgame_enums)
    certain_locked = [sum(inf.certain[t] for inf in winners) for t in range(27)]
    # 换牌已知: 你换给某家的牌, 只要没从他手里出来(打出/碰杠/被抢杠), 就一定还捏在他暗手里。
    # 这是张数守恒的严格下限, 和"已胡者100%锁定"一样确定, 所以同样要从未定位张数里扣掉。
    swap_locked = [0] * 27
    for _seat, _floor in swap_floors(state).items():
        for _t, _c in enumerate(_floor):
            swap_locked[_t] += _c
    locked_total = [certain_locked[t] + swap_locked[t] for t in range(27)]
    eff_row = [max(0, counts.unseen[t] - locked_total[t]) for t in range(27)]
    can_run = run_capability(eff_row)
    # 牌墙确定牌:已胡者除锁定张数外不可能再多拿这张, 且所有未胡对手都定缺这一门
    # => 这些牌没有别的去处, 只可能还在牌墙里
    # 注意 winner_exp 含 certain_locked 部分, 要先减掉再判断"是否可能额外持有"
    wall_locked = [0] * 27
    for t in range(27):
        if eff_row[t] <= 0 or (winner_exp[t] - certain_locked[t]) > 1e-6:
            continue
        suit = SUIT_ORDER[t // 9]
        holder_possible = any(
            p.seat != state.perspective and not p.won and p.void_suit != suit for p in state.players
        )
        if not holder_possible:
            wall_locked[t] = eff_row[t]
    rows = []
    for t in range(27):
        eff_unseen = eff_row[t]
        blockers = run_blockers(t, eff_row) if eff_unseen and not can_run[t] else []
        rows.append(
            {
                "tile": label(t),
                "seen": counts.seen[t],
                "unseen": counts.unseen[t],
                "certain_locked": certain_locked[t],
                "swap_locked": swap_locked[t],
                "locked": locked_total[t],
                "effective_unseen": eff_unseen,
                "exhausted": eff_unseen == 0,
                "run_capable": can_run[t],
                "break_by": [label(b) for b in blockers],
                "wall_certain": wall_locked[t],
                "seen_from": breakdown_text(breakdown[t]),
                "wall_expected": round(wall_exp[t], 2),
                "winner_expected": round(winner_exp[t], 2),
                "active_opp_expected": round(active_opp_exp[t], 2),
            }
        )

    # 按花色汇总残局推理(定缺集中度 + 已胡者该花色高概率持牌 + 墙内占比 + 1~9去向拆分)
    suit_summary: list[dict] = []
    for s_idx, s_code in enumerate(SUIT_ORDER):
        base = s_idx * 9
        opp_void_seats = []
        for p in state.players:
            if p.seat == state.perspective:
                continue
            if p.void_suit == s_code:
                nm = seat_name(p.seat, state.perspective)
                opp_void_seats.append(f"{nm}(已胡)" if p.won else nm)
        s_unseen = sum(counts.unseen[base + r] for r in range(9))
        s_wall = sum(wall_exp[base + r] for r in range(9))
        s_win = sum(winner_exp[base + r] for r in range(9))
        s_opp = sum(active_opp_exp[base + r] for r in range(9))
        winner_clues: list[dict] = []
        for inf in winners:
            p = state.players[inf.seat]
            if p.void_suit == s_code:
                continue
            s_inf_exp = sum(inf.expected[base + r] for r in range(9))
            rec = state.win_of(inf.seat)
            how = "自摸" if rec.self_draw else ("抢杠胡" if rec.robbing_kong else "点炮胡")
            hot = []
            certain_in_suit = [
                {"tile": label(base + r), "count": int(inf.certain[base + r])}
                for r in range(9)
                if inf.certain[base + r] > 0
            ]
            if inf.hold_prob is not None:
                cands = sorted(
                    ((base + r, inf.hold_prob[base + r], inf.expected[base + r]) for r in range(9) if inf.hold_prob[base + r] >= 0.25 and inf.certain[base + r] == 0),
                    key=lambda x: -x[1],
                )[:4]
                hot = [{"tile": label(t), "prob": round(pr, 3), "expected": round(ex, 2)} for t, pr, ex in cands]
            if s_inf_exp >= 0.35 or hot or certain_in_suit:
                winner_clues.append(
                    {
                        "seat": inf.seat,
                        "name": seat_name(inf.seat, state.perspective),
                        "how": how,
                        "tile": label(rec.tile) if rec.tile else "未知",
                        "candidate_count": int(len(inf.candidates)) if inf.status == STATUS_COMPLETE else None,
                        "suit_expected": round(s_inf_exp, 2),
                        "certain_tiles": certain_in_suit,
                        "hot_tiles": hot,
                    }
                )
        tiles_detail = [
            {
                "rank": r + 1,
                "tile": label(base + r),
                "unseen": counts.unseen[base + r],
                "certain_locked": certain_locked[base + r],
                "swap_locked": swap_locked[base + r],
                "locked": locked_total[base + r],
                "effective_unseen": eff_row[base + r],
                "run_capable": can_run[base + r],
                "break_by": [label(b) for b in (run_blockers(base + r, eff_row) if eff_row[base + r] and not can_run[base + r] else [])],
                "wall_expected": round(wall_exp[base + r], 2),
                "winner_expected": round(winner_exp[base + r], 2),
                "active_opp_expected": round(active_opp_exp[base + r], 2),
            }
            for r in range(9)
        ]
        isolated = [label(base + r) for r in range(9) if eff_row[base + r] > 0 and not can_run[base + r]]
        suit_summary.append(
            {
                "suit": s_code,
                "label": suit_label(s_code),
                "is_my_void": state.me.void_suit == s_code,
                "opp_void_count": len(opp_void_seats),
                "void_seats": opp_void_seats,
                "unseen": s_unseen,
                "wall_expected": round(s_wall, 2),
                "wall_share": round(s_wall / counts.wall, 3) if counts.wall > 0 else 0.0,
                "winner_expected": round(s_win, 2),
                "active_opp_expected": round(s_opp, 2),
                "isolated": isolated,
                "isolated_blockers": sorted({lib for r in range(9) if eff_row[base + r] > 0 and not can_run[base + r] for lib in (label(b) for b in run_blockers(base + r, eff_row))}),
                "winner_clues": winner_clues,
                "tiles": tiles_detail,
            }
        )

    findings: list[Finding] = []
    exhausted = counts.exhausted
    if exhausted:
        findings.append(
            certain(
                "remaining",
                f"已绝(四张全部现身):{'、'.join(label(t) for t in exhausted)}",
                [f"{label(t)}:{breakdown_text(breakdown[t])}" for t in exhausted],
                tiles=[label(t) for t in exhausted],
            )
        )
    hidden = "、".join(f"{seat_name(seat, state.perspective)} {count} 张" for seat, count in counts.hidden.items() if count)
    findings.append(
        counted(
            "remaining",
            f"没出现的牌共 {counts.total_unseen} 张:牌墙 {counts.wall} 张,其余在别人手里",
            [f"看不见的暗手牌:{hidden or '无'}"],
        )
    )
    if pool_total > 0 and counts.wall > 0:
        findings.append(
            probable(
                "remaining",
                "每种牌在牌墙里的期望张数见余牌表",
                [
                    f"在牌墙和在场对手暗手牌之间分布的牌共约 {pool_total:.0f} 张,其中牌墙 {counts.wall} 张",
                    "已结合已胡者反推、换牌底牌与在场对手定缺清门进度校正牌墙占比",
                ],
            )
        )

    # 换牌已知: 你换出去的牌只要没从他手里出来, 就还捏在他暗手里 —— 这几张已从"未定位"里扣掉
    if any(swap_locked):
        swap_lines = [
            f"{seat_name(seat, state.perspective)} 手里一定还有:{floor_text(floor)}(你换给他的, 既没打出也没碰杠出去)"
            for seat, floor in swap_floors(state).items()
            if any(floor)
        ]
        findings.append(
            counted(
                "remaining",
                "换牌已知:这些张已经不在牌堆里,谁也摸不到",
                swap_lines + ["换出去的牌只会以'打出'或'碰杠从手里拿出'离开他, 这些都摆在明面上, 所以这是严格下限"],
            )
        )

    # 断链:能凑成顺子的张已经绝了, 剩下的同类牌只剩对子/刻子一种用途
    for summary in suit_summary:
        iso = summary.get("isolated") or []
        if not iso:
            continue
        blockers = summary.get("isolated_blockers") or []
        detail = next((f"{t['tile']} 缺 {'、'.join(t['break_by'])}" for t in summary["tiles"] if t["tile"] in iso and t["break_by"]), "")
        findings.append(
            probable(
                "remaining",
                f"{summary['label']} 断了顺子:{'、'.join(iso)} 只剩对子/刻子用途",
                [
                    f"让它们成顺子的牌已经绝了:{'、'.join(blockers) or '同门两侧'}"
                    + (f"({detail})" if detail else ""),
                    "这类牌没人会为搭子留手, 摸到基本直接打出来 —— 听它们更容易被人送上门",
                ],
                tiles=iso,
            )
        )
    locked_items = [(label(t), wall_locked[t]) for t in range(27) if wall_locked[t]]
    if locked_items:
        who_voids = [
            f"{seat_name(p.seat, state.perspective)} 定缺{suit_label(p.void_suit)}"
            for p in state.players
            if p.seat != state.perspective and not p.won and p.void_suit
        ]
        findings.append(
            certain(
                "wall_certain",
                f"牌墙里一定还有:{'、'.join(f'{n}×{c}' if c > 1 else n for n, c in locked_items)}",
                [
                    f"这些牌已经没有别的去处:牌墙还剩 {counts.wall} 张,而这 {sum(c for _, c in locked_items)} 张只可能落在里面",
                    f"已胡者的所有可能牌型里都没有它们",
                    *(who_voids or ["在场对手都还在牌局里,但这一门已被定缺封死"]),
                ],
                tiles=[{"tile": n, "count": c} for n, c in locked_items],
            )
        )
    return rows, suit_summary, findings


def _winner_section(state: AssistantState, winners: list[WinnerInference]) -> tuple[list[dict], list[Finding]]:
    from assistant.tiles import SUIT_ORDER

    items: list[dict] = []
    findings: list[Finding] = []
    for inference in winners:
        record = state.win_of(inference.seat)
        who = seat_name(inference.seat, state.perspective)
        view = state.players[inference.seat]
        how = "自摸" if record.self_draw else ("抢杠胡" if record.robbing_kong else f"点炮(放炮:{seat_name(record.from_seat, state.perspective)})")
        tile_text = label(record.tile) if record.tile else "未知"
        sure = [(t, c) for t, c in enumerate(inference.certain) if c]
        win_idx = tidx(record.tile) if record.tile else -1

        def _sure_text(t: int, c: int) -> str:
            lo, hi = inference.win_range if (inference.win_range and t == win_idx) else (c, c)
            if hi > lo:
                return f"{label(t)}×{lo}~{hi}"
            return label(t) + (f"×{c}" if c > 1 else "")

        item: dict[str, Any] = {
            "seat": inference.seat,
            "name": who,
            "tile": tile_text,
            "how": how,
            "hidden_count": inference.hidden_count,
            "status": inference.status,
            "joint": inference.joint,
            "certain_tiles": [
                {"tile": label(t), "code": f"{(t % 9) + 1}{SUIT_ORDER[t // 9]}", "count": int(c)} for t, c in sure
            ],
        }
        if inference.cannot:
            item["impossible_tiles"] = [
                {"tile": label(t), "code": f"{(t % 9) + 1}{SUIT_ORDER[t // 9]}"} for t in inference.cannot
            ]
        findings.append(
            certain(
                "winners",
                f"{who}{how}胡了{tile_text},手牌扣着 {inference.hidden_count} 张",
                [f"副露 {len(view.melds)} 组", _void_text(view.void_suit)],
            )
        )
        if sure:
            win_basis = (
                ["胡牌张的顺子两头都被绝张堵死,只能当将(再要 1 张)或刻子(再要 2 张),所以他暗手里一定还有它"]
                if any(t == win_idx and inference.win_range for t, _ in sure)
                else ["所有合法胡牌组合均必然包含这些牌(含断张顺子必含推理)"]
            )
            findings.append(
                certain(
                    "winners",
                    f"{who}手里一定有:{'、'.join(_sure_text(t, c) for t, c in sure)}",
                    [*win_basis, "全局有效余牌与其他对手持有上限已同步扣除"],
                )
            )
        if inference.cannot:
            findings.append(
                certain(
                    "winners",
                    f"{who}手里一定没有:{'、'.join(label(t) for t in inference.cannot)}",
                    [
                        "完整胡牌型里每张牌只能落在顺子、刻子或将里",
                        "这几张对外都只剩 1 张:当不成将(要 2 张),更当不成刻子(要 3 张)",
                        "顺子这两头又都被绝张堵死 —— 所以它们只可能在牌墙,或在未胡的对手手里",
                    ],
                )
            )
        if inference.status == STATUS_COMPLETE:
            order = [int(i) for i in np.argsort(-inference.weights, kind="stable")]
            item["candidates"] = [
                {"hand": _hand_text(inference.candidates[i]), "weight": round(float(inference.weights[i]), 4)} for i in order[:30]
            ]
            item["candidate_count"] = len(inference.candidates)
            findings.append(
                counted(
                    "winners",
                    f"{who}的暗手牌只可能是这 {len(inference.candidates)} 种组合之一",
                    [f"{_hand_text(inference.candidates[i])} + {tile_text}" for i in order[:8]]
                    + (["已和另一名胡牌者做联合约束(两人合计用量不超过未现张数)"] if inference.joint else []),
                )
            )
            hold = sorted(
                ((t, p) for t, p in enumerate(inference.hold_prob or ()) if 0.05 <= p < 0.999),
                key=lambda x: -x[1],
            )[:8]
            if hold:
                item["hold_prob"] = [{"tile": label(t), "prob": round(p, 3)} for t, p in hold]
                findings.append(
                    probable(
                        "winners",
                        f"{who}手里各种牌的概率(按组合数加权)",
                        [f"有{label(t)}:约 {p:.0%}" for t, p in hold],
                    )
                )
        elif inference.status == STATUS_TOO_MANY:
            if inference.hold_prob is not None:
                hold = sorted(
                    ((t, p) for t, p in enumerate(inference.hold_prob) if 0.05 <= p < 0.999),
                    key=lambda x: -x[1],
                )[:8]
                if hold:
                    item["hold_prob"] = [{"tile": label(t), "prob": round(p, 3)} for t, p in hold]
                basis = ["组合过多暂不逐一列举,已通过分花色动态规划(DP)线性算出精确持牌率与期望张数"]
            else:
                basis = ["余牌再少一些后会自动展开", "期望持有按未现张数在他的非缺门花色里均摊估算"]
            if sure or inference.cannot:
                basis.insert(0, "上面那几条 一定有 / 一定没有 是逐张推的,不依赖组合枚举,依然成立")
            findings.append(
                counted(
                    "winners",
                    f"{who}可能的组合超过 {ENUM_LIMIT} 种," + ("已用分花色DP算精确持牌率" if inference.hold_prob is not None else "只给确定结论不列明细"),
                    basis,
                )
            )
        elif inference.status == STATUS_NO_CANDIDATE:
            findings.append(
                certain(
                    "winners",
                    f"按现有牌面找不到{who}任何能胡的组合,牌面信息可能有误",
                    ["请核对录入的牌河、副露和胡牌张"],
                )
            )
        else:
            findings.append(counted("winners", f"{who}的胡牌张不确定,无法反推", []))
        items.append(item)
    return items, findings


def _void_text(void: str | None) -> str:
    from assistant.tiles import suit_label

    return f"定缺{suit_label(void)}" if void else "定缺未知"


def analyze(state: AssistantState) -> Report:
    started = time.perf_counter()
    errors = conservation_errors(state)
    report = Report(state=state, errors=errors)
    if errors:
        # 牌面不守恒时,任何"确定"结论都可能是错的,只报警不出结论。
        report.sections = {"alerts": [certain("alert", "牌面信息不一致,已停止输出结论", errors)]}
        report.elapsed_ms = (time.perf_counter() - started) * 1000
        return report

    counts = compute_counts(state)
    report.counts = counts
    sections: dict[str, list[Finding]] = {}

    if state.phase in ("swap_three", "declare_void"):
        report.opening_info, sections["opening"] = analyze_opening(state)
    else:
        floors = swap_floors(state)
        winners = infer_winners(state, counts, floors=floors)
        opp_reads = read_all_opponents(state, floors)
        endgame_enums = enumerate_endgame_opponents(state, counts, winners, floors, opp_reads)
        report.winners = winners
        report.opponent_reads = [r.to_dict() for r in opp_reads.values()]
        report.endgame_enums = [e.to_dict() for e in endgame_enums.values()]
        # 每家"可能在等哪张牌"的概率表(界面直接贴在每家旁边)
        report.opp_waits = opponent_wait_tables(
            state, counts, winners, floors, reads=opp_reads, enums=endgame_enums
        )
        report.winner_items, sections["winners"] = _winner_section(state, winners)
        report.remaining_rows, report.suit_inference, sections["remaining"] = _remaining_section(state, counts, winners, floors, opp_reads=opp_reads, endgame_enums=endgame_enums)
        if not state.me.won and state.own_hand:
            report.danger_rows, danger_findings = analyze_danger(
                state, counts, winners, floors, opponent_reads=opp_reads, endgame_enums=endgame_enums
            )
            # 在安全度面板顶部置入对手听牌进度与大牌型预警摘要
            read_findings: list[Finding] = []
            for r in opp_reads.values():
                if r.holds_known_void:
                    continue
                if r.threats or r.tenpai_prob >= 0.45:
                    threat_txt = f" | 警戒:{'、'.join(r.threats)}" if r.threats else ""
                    read_findings.append(
                        probable(
                            "danger",
                            f"{r.name}听牌进度估计约 {r.tenpai_prob:.0%}{threat_txt}",
                            list(r.basis),
                            seat=r.seat,
                            prob=r.tenpai_prob,
                            assumption="基于副露数、非缺门弃牌节奏与牌河花色偏向在大样本对局上标定的经验概率。",
                        )
                    )
            sections["danger"] = read_findings + danger_findings
            report.own_info, sections["own_hand"] = analyze_own_hand(
                state, counts, winners=winners, floors=floors, danger_rows=report.danger_rows, opp_reads=opp_reads, endgame_enums=endgame_enums
            )
        sections["alerts"] = build_alerts(
            state,
            report.own_info,
            report.danger_rows,
            counts=counts,
            winners=winners,
            opp_reads=opp_reads,
        )
        tracking = swap_tracking(state)
        if tracking:
            sections["opening"] = tracking
    report.sections = sections
    report.elapsed_ms = (time.perf_counter() - started) * 1000
    return report
