"""计数层:已现、未现、绝张、未知区规模,以及守恒校验。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from assistant.state import AssistantState
from assistant.tiles import label, tidx


@dataclass(frozen=True)
class TileCounts:
    seen: tuple[int, ...]  # 27 种牌各自已现张数(视角玩家看得见的)
    unseen: tuple[int, ...]  # 4 - 已现
    total_unseen: int
    wall: int
    hidden: dict[int, int]  # 对手座位 -> 看不见的暗手牌张数

    @property
    def exhausted(self) -> list[int]:
        return [index for index, count in enumerate(self.unseen) if count == 0]


def seen_counts(state: AssistantState) -> list[int]:
    counts = [0] * 27
    for tile in state.own_hand:
        counts[tidx(tile)] += 1
    for view in state.players:
        for tile in view.river:
            counts[tidx(tile)] += 1
        for meld in view.melds:
            counts[tidx(meld.tile)] += meld.size
    for record in state.wins:
        # 点炮胡的那张还在放炮者牌河里,已计入;自摸和抢杠胡的那张是单独亮出来的。
        # 视角玩家自己自摸的那张在自己手里,已计入。
        if record.tile is not None and (record.self_draw or record.robbing_kong) and record.seat != state.perspective:
            counts[tidx(record.tile)] += 1
    return counts


def compute_counts(state: AssistantState) -> TileCounts:
    seen = seen_counts(state)
    unseen = tuple(max(0, 4 - count) for count in seen)
    hidden = {view.seat: view.hidden_count for view in state.opponents()}
    return TileCounts(
        seen=tuple(seen),
        unseen=unseen,
        total_unseen=sum(unseen),
        wall=state.wall_count,
        hidden=hidden,
    )


def conservation_errors(state: AssistantState) -> list[str]:
    """录错一张牌就可能算出假绝张,所以任何不守恒都要报警并停止输出确定结论。"""
    errors: list[str] = []
    seen = seen_counts(state)
    for index, count in enumerate(seen):
        if count > 4:
            errors.append(f"{label(index)} 已现 {count} 张,超过 4 张,牌面信息有误")
    total_unseen = sum(max(0, 4 - count) for count in seen)
    hidden_total = sum(view.hidden_count for view in state.opponents())
    expected = state.wall_count + hidden_total
    if total_unseen != expected:
        errors.append(
            f"张数对不上:未现 {total_unseen} 张,但牌墙 {state.wall_count} 张 + 对手暗手牌 {hidden_total} 张 = {expected} 张"
        )
    return errors


def seen_breakdown(state: AssistantState) -> list[dict[str, int]]:
    """每种牌已现张数的来源:自己手里、牌河、副露、单独亮出的胡牌张。"""
    rows = [{"own": 0, "river": 0, "meld": 0, "win": 0} for _ in range(27)]
    for tile in state.own_hand:
        rows[tidx(tile)]["own"] += 1
    for view in state.players:
        for tile in view.river:
            rows[tidx(tile)]["river"] += 1
        for meld in view.melds:
            rows[tidx(meld.tile)]["meld"] += meld.size
    for record in state.wins:
        if record.tile is not None and (record.self_draw or record.robbing_kong) and record.seat != state.perspective:
            rows[tidx(record.tile)]["win"] += 1
    return rows


def breakdown_text(row: dict[str, int]) -> str:
    names = {"own": "你手里", "river": "牌河", "meld": "副露", "win": "亮出的胡牌张"}
    return "、".join(f"{names[key]} {count}" for key, count in row.items() if count)


def _runs_of(index: int) -> list[tuple[int, int, int]]:
    """某张牌能参与的顺子(同花色内, 1~9 内)。"""
    base = (index // 9) * 9
    rank = index % 9
    return [(base + lo, base + lo + 1, base + lo + 2) for lo in (rank - 2, rank - 1, rank) if 0 <= lo <= 6]


def run_capability(effective_unseen: Sequence[int]) -> list[bool]:
    """每种牌是否还有可能被别人组成顺子。

    只要它能参与的每个顺子里都有一张已经绝了(有效余牌为 0), 它就只剩对子/刻子一种用途。
    这类牌没人会为了搭子留手, 摸到基本直接打出来 —— 是判断"听口会不会被送上门"的关键。
    """
    return [any(all(effective_unseen[slot] > 0 for slot in run) for run in _runs_of(index)) for index in range(27)]


def run_blockers(index: int, effective_unseen: Sequence[int]) -> list[int]:
    """让某张牌组不成顺子的那些已绝张(用来解释断链原因)。"""
    runs = _runs_of(index)
    if not runs:
        return []
    if any(all(effective_unseen[slot] > 0 for slot in run) for run in runs):
        return []
    dead = {slot for run in runs for slot in run if effective_unseen[slot] <= 0}
    return sorted(dead)


# 对手"愿不愿意把这张牌打出来"的粗估: 断链牌只能当对子/刻子, 摸到基本直接打;
# 活张对手留着有用, 多数时候攥在手里。wall_expected 已经告诉你它在不在牌墙里,
# 这两档只负责拆解"不在墙里的那部分还有多少机会被送出来"。
SEND_RATE_BROKEN = 0.80
SEND_RATE_LIVE = 0.12

# v2 口径(影子测试用, 默认关闭):
# 旧口径只在"墙里彻底没牌"时才拆解送牌率, 只要墙里还有一点就按牌面剩余全额算,
# 于是 "墙 1.3 + 他家 0.1" 和 "墙 0.85 + 他家 1.15" 都被记成 2 张。
# v2 直接算 可得 = 墙内期望 + 他家持有 x 送牌率, 送牌率第一判据是"对手定缺这门"
# (摸到必打, 规则事实), 其次才是"这张牌对手能不能用顺子组"(断链只能当对子, 更愿意打)。
WAIT_MASS_V2 = False
# 200 局实测标定 (outputs/_calib_send.py, 只统计"之后至少还有5巡"的快照, 8巡内被打出的比例):
#   定缺牌      0.998  (规则强制打出, 几乎必送)
#   断链·孤张   0.412      断链·成对 0.181
#   活张·孤张   0.404      活张·成对 0.229
# 结论: "断链会被送"这个前提不成立 —— 断链孤张和活张孤张一样(0.41 vs 0.40),
#       真正决定会不会被打出来的是"孤张还是成对"(0.40 vs 0.20), 不是能不能组顺子。
SEND_RATE_VOID = 0.98
SEND_RATE_SINGLE = 0.40
SEND_RATE_PAIR = 0.20
PAIR_EXPECTED = 1.5   # 他家持有期望超过这个数, 大概率是成对而非孤张

# wall_expected 低于这个值视为"这张牌基本不在牌墙里"
WALL_EMPTY = 0.05


def wait_mass(wait: dict, n_void: int | None = None, n_active: int | None = None) -> float:
    """一个听口真正能变成胡牌的期望张数(而不是牌面还剩几张)。

    「牌面剩余」不等于「可得张数」: 若某张听口已经被证明不在牌墙里
    (wall_expected ≈ 0, 也就是不是扣在已胡者手里就是压在对手暗手里),
    自己能摸到的部分就是 0, 只剩对手愿不愿意打出来:
    断链牌 0.80 / 活张 0.12。

    wall_expected 明显 > 0 时旧口径保持"牌面剩余", 不做全局缩放 ——
    这条只修"确定摸不到却按满额算"的漏, 不改变正常听口的相对强弱。

    WAIT_MASS_V2 打开后改为逐张拆解: 可得 = 墙内期望 + 他家持有 x 送牌率,
    送牌率先看"对手是否定缺这门"(摸到必打), 再看断链(只能当对子)。
    n_void / n_active: 在场对手里定缺该花色的家数 / 在场对手总数。
    """
    try:
        rem = float(wait.get("remaining") or 0)
    except (TypeError, ValueError):
        return 0.0
    if rem <= 0:
        return 0.0
    w_exp = wait.get("wall_expected")
    if w_exp is None:
        return rem
    w_exp = max(0.0, float(w_exp))
    aopp = wait.get("active_opp_expected")
    if WAIT_MASS_V2 and aopp is not None:
        aopp = max(0.0, float(aopp))
        if n_void is not None and n_active is not None and n_active > 0 and n_void >= n_active:
            send = SEND_RATE_VOID
        elif aopp >= PAIR_EXPECTED:
            send = SEND_RATE_PAIR
        else:
            send = SEND_RATE_SINGLE
        return min(rem, w_exp + aopp * send)
    if w_exp >= WALL_EMPTY:
        return rem
    send = SEND_RATE_BROKEN if wait.get("run_capable") is False else SEND_RATE_LIVE
    return rem * send


def wall_backed_count(wait: dict) -> float:
    """这张听口里"确实还在牌墙里、自己摸得到"的张数。

    已证明不在墙里(wall_expected ≈ 0, 牌压在对手暗手里或扣在已胡者手里)时返回 0 ——
    自摸概率不能按牌面剩余张数算, 否则死口会被当成活口。
    """
    try:
        rem = float(wait.get("remaining") or 0)
    except (TypeError, ValueError):
        return 0.0
    if rem <= 0:
        return 0.0
    w_exp = wait.get("wall_expected")
    if w_exp is None:
        return rem
    w_exp = max(0.0, float(w_exp))
    if w_exp >= WALL_EMPTY:
        return rem
    return 0.0


def p_draw_any(total: float, good: float, draws: int) -> float:
    """从 total 张里摸 draws 张, 至少摸到一张 good 的概率(允许小数张数)。"""
    if draws <= 0 or good <= 0 or total <= 0:
        return 0.0
    p_miss = 1.0
    for i in range(int(draws)):
        denom = total - i
        if denom <= 0:
            break
        p_miss *= max(0.0, 1.0 - min(good, denom) / denom)
    return 1.0 - p_miss
