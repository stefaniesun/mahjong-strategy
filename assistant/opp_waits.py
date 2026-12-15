"""每家"可能在等哪张牌"的概率表 (opp_waits)。

在牌桌界面里直接贴给每家看, 尾盘尤其有用: 一眼看出哪张牌打出去最可能点炮。

口径沿用 analyze_danger 的单张点炮概率:
- 形状可行性: 以 t 为胡牌张的所有等待形状, 逐个用"对手可持有上限"+"暗手随机部分"的超几何概率
  求出他真的能凑出这个搭子的概率;
- 再交给 estimate_dealin_prob 做牌河/现物/壁断/清一色门的经验校准;
- 若该对手已被残局精确枚举(endgame_enum)覆盖, 按 0.72*精确后验 + 0.28*经验值 混合,
  与安全度面板完全一致, 不会出现"两家说的不一样"。

与 analyze_danger 唯一的区别是遍历全部 27 张牌(而不是只遍历自己手里的牌), 这样界面才能
显示"他可能在等什么", 而不只是"我打这张危不危险"。
"""
from __future__ import annotations

from typing import Any

from assistant.counting import TileCounts
from assistant.danger import Floors, _p_none, holding_caps, random_pool, wait_shapes
from assistant.opponent_read import OpponentRead, estimate_dealin_prob
from assistant.state import AssistantState
from assistant.tiles import label, seat_name, suit_of, tidx
from assistant.winner_inference import WinnerInference

TOP_N = 5
MIN_PROB = 0.02
# 一手听牌平均等几张牌(单钓1/边张1/嵌张1/两面2/对倒2)。40 局残局精确枚举实测
# sum(P(听 t | 已听)) ≈ 1.0~1.2, 取 1.2 作为"未枚举对手"归一化的质量基准,
# 这样两种来源的百分比可以直接横向比较(都表示"他听这张的概率", 且总和就是口数)。
WAITS_MEAN = 1.2


def opponent_wait_tables(
    state: AssistantState,
    counts: TileCounts,
    winners: list[WinnerInference],
    floors: Floors | None = None,
    reads: dict[int, OpponentRead] | None = None,
    enums: dict | None = None,
    top_n: int = TOP_N,
) -> list[dict[str, Any]]:
    floors = floors or {}
    reads = reads or {}
    enums = enums or {}
    pool, pool_total = random_pool(counts, winners, floors)
    zero = (0,) * 27
    out: list[dict[str, Any]] = []

    for view in state.active_opponents():
        read = reads.get(view.seat)
        tp = float(read.tenpai_prob) if read is not None else 0.0
        caps = holding_caps(state, counts, winners, view, floors)
        floor = floors.get(view.seat, zero)
        free_count = view.hidden_count - sum(floor)
        enum = enums.get(view.seat)
        rows: list[dict[str, Any]] = []

        for t in range(27):
            if view.void_suit is not None and suit_of(t) == view.void_suit:
                continue
            if counts.unseen[t] <= 0:
                continue
            need_shapes = []
            for name, needed in wait_shapes(t):
                need_counts: dict[int, int] = {}
                for x in needed:
                    need_counts[x] = need_counts.get(x, 0) + 1
                if len(needed) > view.hidden_count:
                    continue
                if any(caps[x] < n for x, n in need_counts.items()):
                    continue
                missing = [x for x, n in need_counts.items() if floor[x] < n]
                shape = {"name": name, "possible": True, "known": not missing}
                if not missing:
                    shape["hold_prob"] = 1.0
                elif free_count > 0 and pool_total > 0:
                    shape["hold_prob"] = _shape_prob(missing, pool, pool_total, free_count)
                else:
                    shape["hold_prob"] = 0.0
                need_shapes.append(shape)
            if not need_shapes:
                continue

            if read is None or tp <= 0.0:
                weight = 0.0
                tags: list[str] = []
            else:
                prob, tags = estimate_dealin_prob(t, read, counts, need_shapes)
                weight = prob / tp  # 去掉 tenpai 缩放, 只留"若已听, 等这张"的相对权重
            if weight <= 0.0:
                continue
            exact_cond = None
            if enum is not None:
                exact_cond = float(enum.exact_wait_prob[t])
                if enum.complete and exact_cond <= 1e-9:
                    continue  # 精确枚举证明这张不是他的听口
            rows.append(
                {
                    "idx": t,
                    "weight": weight,
                    "exact_cond": exact_cond,
                    "tags": tags[:2],
                    "known": any(s.get("known") for s in need_shapes),
                }
            )

        # 归一化: 一手听牌平均只等 WAITS_MEAN 张牌, 原来 27 张各给 30% 总和是 8 倍, 会误导
        if rows and tp > 0:
            if enum is not None and enum.complete:
                for r in rows:
                    r["prob"] = float(r["exact_cond"] or 0.0) * tp
                scale_note = "精确枚举"
            else:
                total_w = sum(r["weight"] for r in rows)
                scale = (tp * WAITS_MEAN / total_w) if total_w > 0 else 0.0
                for r in rows:
                    r["prob"] = r["weight"] * scale
                scale_note = "粗估"
            for r in rows:
                r["prob"] = min(0.95, max(0.0, r["prob"]))

        rows.sort(key=lambda r: -r.get("prob", 0.0))
        top = [r for r in rows[:top_n] if r.get("prob", 0.0) >= MIN_PROB]
        if enum is not None and enum.complete:
            source = "enum"
        else:
            source = "shape"
        out.append(
            {
                "seat": view.seat,
                "name": seat_name(view.seat, state.perspective),
                "tenpai_prob": round(tp, 3),
                "tenpai_level": getattr(read, "tenpai_level", None) if read is not None else None,
                "hidden": view.hidden_count,
                "n_melds": len(view.melds),
                "source": source,
                "scale_note": scale_note if rows and tp > 0 else "未听",
                "waits": [
                    {
                        "tile": label(r["idx"]),
                        "prob": round(r["prob"], 4),
                        "tags": r["tags"],
                        "known": r["known"],
                        "exact": bool(r["exact_cond"]),
                    }
                    for r in top
                ],
                "n_possible": len(rows),
                "cannot_win": [label(x) for x in sorted({tidx(t) for t in view.cannot_win_since_tedashi})][:8],
                "passed": [label(x) for x in sorted({tidx(t) for t in view.passed_since_tedashi if t not in view.cannot_win_since_tedashi})][:6],
            }
        )
    return out


def _shape_prob(missing: list[int], pool: list[float], pool_total: float, free_count: int) -> float:
    if len(missing) == 1:
        prob = 1.0 - _p_none(pool_total, free_count, pool[missing[0]])
    elif len(missing) == 2:
        a, b = missing
        prob = (
            1.0
            - _p_none(pool_total, free_count, pool[a])
            - _p_none(pool_total, free_count, pool[b])
            + _p_none(pool_total, free_count, pool[a] + pool[b])
        )
    else:
        # 三张以上: 取"至少有一张"的补集近似, 避免组合爆炸
        none = 1.0
        for x in missing:
            none *= _p_none(pool_total, free_count, pool[x])
        prob = 1.0 - none
    return max(0.0, min(1.0, prob))
