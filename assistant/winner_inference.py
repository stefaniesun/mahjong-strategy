"""已胡者手牌反推。

胡牌者只亮出胡的那一张,手牌扣着。已知:胡牌张、副露、定缺、暗手牌张数、全场每种牌还剩几张没出现。
满足"暗手牌 H + 胡牌张 能构成胡牌(标准型或七对)、H 不含缺门牌、每种牌用量不超过未现张数"的 H,
就是他手里可能的全部组合(计数档)。每个组合按"这些牌还剩几张"加权,得到每种牌在他手里的概率(概率档)。

枚举按花色拆开:面子和对子都不跨花色,每门花色内的组合数很小且可缓存,再用 numpy 做跨花色的笛卡尔积。
当总组合数超过 ENUM_LIMIT 时,不展开完整矩阵,而是通过分花色动态规划(DP)线性计算精确边缘期望、
持牌概率与交集必然持有张数。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from assistant.counting import TileCounts
from assistant.state import AssistantState
from assistant.tiles import SUIT_ORDER, tidx
from decision_core.inference.behavioral_likelihood import (
    contexts_from_plain_discards,
    hand_behavioral_weights,
)

ENUM_LIMIT = 20_000  # 单人可能组合超过这个数就不展开(改用分花色 DP 算精确边缘分布)
JOINT_LIMIT = 400_000  # 两名胡牌者联合过滤的组合对上限

STATUS_COMPLETE = "complete"
STATUS_TOO_MANY = "too_many"
STATUS_UNKNOWN_TILE = "unknown_tile"
STATUS_NO_CANDIDATE = "no_candidate"

_EMPTY = np.zeros((0, 27), dtype=np.int64)

# 单门花色内的面子选项:9 种刻子 + 7 种顺子(按点数从 0 计)
_MELD_OPTIONS: tuple[tuple[str, int], ...] = tuple([("pong", r) for r in range(9)] + [("chow", r) for r in range(7)])

# C(n, k) 查表,n、k 都不超过 4(每种牌最多 4 张)
_COMB = np.array([[math.comb(n, k) for k in range(5)] for n in range(5)], dtype=np.float64)
# 去重用:每行 27 个 0..4 的数按 5 进制编码成一个整数(5^27 < 2^63,int64 放得下)
_POW5 = np.array([5**i for i in range(27)], dtype=np.int64)


@dataclass(frozen=True, eq=False)
class WinnerInference:
    seat: int
    tile: str | None
    hidden_count: int
    status: str
    candidates: np.ndarray = field(default_factory=lambda: _EMPTY)  # (N, 27):每行一种可能的暗手牌
    weights: np.ndarray = field(default_factory=lambda: np.zeros(0))  # 与 candidates 对应,已归一化
    joint: bool = False  # 是否和另一名胡牌者做过联合约束
    certain: tuple[int, ...] = (0,) * 27  # 所有可能组合里都有的最少张数(确定档)
    expected: tuple[float, ...] = (0.0,) * 27  # 每种牌的期望张数(概率档)
    hold_prob: tuple[float, ...] | None = None  # 至少持有 1 张的概率(概率档);未展开时为 None
    cannot: tuple[int, ...] = ()  # 完整胡牌型里放不进的牌 —— 他一定没有(确定档,与组合数无关)
    win_range: tuple[int, int] | None = None  # 胡牌张在他暗手里的张数区间(与组合数无关)

    @property
    def complete(self) -> bool:
        return self.status == STATUS_COMPLETE


@lru_cache(maxsize=131072)
def _suit_standard_configs(caps: tuple[int, ...], n_melds: int, with_pair: bool) -> tuple[tuple[int, ...], ...]:
    """一门花色内,恰好 n_melds 组面子(可再加一对将)、且不超过 caps 的所有张数分布。"""
    results: set[tuple[int, ...]] = set()
    counts = [0] * 9

    def finish() -> None:
        if not with_pair:
            results.add(tuple(counts))
            return
        for r in range(9):
            if counts[r] + 2 <= caps[r]:
                counts[r] += 2
                results.add(tuple(counts))
                counts[r] -= 2

    def rec(start: int, remaining: int) -> None:
        if remaining == 0:
            finish()
            return
        for i in range(start, len(_MELD_OPTIONS)):
            kind, r = _MELD_OPTIONS[i]
            if kind == "pong":
                if counts[r] + 3 <= caps[r]:
                    counts[r] += 3
                    rec(i, remaining - 1)
                    counts[r] -= 3
            elif counts[r] < caps[r] and counts[r + 1] < caps[r + 1] and counts[r + 2] < caps[r + 2]:
                counts[r] += 1
                counts[r + 1] += 1
                counts[r + 2] += 1
                rec(i, remaining - 1)
                counts[r] -= 1
                counts[r + 1] -= 1
                counts[r + 2] -= 1

    rec(0, n_melds)
    return tuple(sorted(results))


@lru_cache(maxsize=131072)
def _suit_pair_configs(caps: tuple[int, ...], n_pairs: int) -> tuple[tuple[int, ...], ...]:
    """一门花色内恰好 n_pairs 个对子(同一张最多当两对,即龙七对的四张)的所有张数分布。"""
    results: set[tuple[int, ...]] = set()
    counts = [0] * 9

    def rec(start: int, remaining: int) -> None:
        if remaining == 0:
            results.add(tuple(counts))
            return
        for r in range(start, 9):
            if counts[r] + 2 <= min(caps[r], 4):
                counts[r] += 2
                rec(r, remaining - 1)
                counts[r] -= 2

    rec(0, n_pairs)
    return tuple(sorted(results))


@lru_cache(maxsize=16384)
def _suit_standard_array(caps: tuple[int, ...], n_melds: int, with_pair: bool) -> np.ndarray:
    return np.asarray(_suit_standard_configs(caps, n_melds, with_pair), dtype=np.int64).reshape(-1, 9)


@lru_cache(maxsize=16384)
def _suit_pair_array(caps: tuple[int, ...], n_pairs: int) -> np.ndarray:
    return np.asarray(_suit_pair_configs(caps, n_pairs), dtype=np.int64).reshape(-1, 9)


def _compositions(total: int, parts: int):
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in _compositions(total - first, parts - 1):
            yield (first,) + rest


def _cartesian(allowed: list[int], arrays: list[np.ndarray]) -> np.ndarray:
    sizes = [a.shape[0] for a in arrays]
    picks = np.indices(sizes).reshape(len(sizes), -1)
    out = np.zeros((picks.shape[1], 27), dtype=np.int64)
    for j, s in enumerate(allowed):
        out[:, s * 9 : (s + 1) * 9] = arrays[j][picks[j]]
    return out


def _build_suit_groups(
    win_index: int,
    fixed_melds: int,
    void_suit: str | None,
    unseen: tuple[int, ...],
    floor: tuple[int, ...] | None = None,
) -> tuple[list[int], list[list[np.ndarray]]] | None:
    """构建按花色拆分的合法配置组列表(不展开笛卡尔积)。返回 (allowed_suits, groups) 或 None(无合法组合)。"""
    allowed = [s for s in range(3) if void_suit is None or SUIT_ORDER[s] != void_suit]
    win_suit, _ = divmod(win_index, 9)
    if win_suit not in allowed or not 0 <= fixed_melds <= 4:
        return None
    caps = list(unseen)
    caps[win_index] += 1  # 完整暗牌 = H + 亮出的胡牌张
    need = list(floor) if floor is not None else [0] * 27
    need[win_index] += 1  # 胡牌张所在花色必须含这张
    if any(need[t] for s in range(3) if s not in allowed for t in range(s * 9, (s + 1) * 9)):
        return None  # 一定有的牌落在他的缺门里,不可能胡

    suit_caps = {s: tuple(caps[s * 9 : (s + 1) * 9]) for s in allowed}
    suit_need = {s: np.asarray(need[s * 9 : (s + 1) * 9], dtype=np.int64) for s in allowed}

    def suit_lists(raw):
        lists = []
        for s, configs in zip(allowed, raw):
            low = suit_need[s]
            if low.any() and len(configs):
                configs = configs[(configs >= low).all(axis=1)]
            if not len(configs):
                return None
            lists.append(configs)
        return lists

    groups: list[list[np.ndarray]] = []
    for meld_split in _compositions(4 - fixed_melds, len(allowed)):
        for pair_pos in range(len(allowed)):
            lists = suit_lists([_suit_standard_array(suit_caps[s], meld_split[j], j == pair_pos) for j, s in enumerate(allowed)])
            if lists is not None:
                groups.append(lists)
    if fixed_melds == 0:
        for pair_split in _compositions(7, len(allowed)):
            lists = suit_lists([_suit_pair_array(suit_caps[s], pair_split[j]) for j, s in enumerate(allowed)])
            if lists is not None:
                groups.append(lists)
    return allowed, groups


@lru_cache(maxsize=256)
def _enumerate_hidden_hands_cached(
    win_index: int,
    fixed_melds: int,
    void_suit: str | None,
    allowed_caps: tuple[tuple[int, tuple[int, ...]], ...],
    limit: int,
    allowed_need: tuple[tuple[int, tuple[int, ...]], ...],
) -> tuple[str, np.ndarray]:
    allowed = [s for s, _ in allowed_caps]
    suit_caps = dict(allowed_caps)
    suit_need = {s: np.asarray(n, dtype=np.int64) for s, n in allowed_need}

    def suit_lists(raw):
        lists = []
        for s, configs in zip(allowed, raw):
            low = suit_need[s]
            if low.any() and len(configs):
                configs = configs[(configs >= low).all(axis=1)]
            if not len(configs):
                return None
            lists.append(configs)
        return lists

    groups = []
    for meld_split in _compositions(4 - fixed_melds, len(allowed)):
        for pair_pos in range(len(allowed)):
            lists = suit_lists([_suit_standard_array(suit_caps[s], meld_split[j], j == pair_pos) for j, s in enumerate(allowed)])
            if lists is not None:
                groups.append(lists)
    if fixed_melds == 0:
        for pair_split in _compositions(7, len(allowed)):
            lists = suit_lists([_suit_pair_array(suit_caps[s], pair_split[j]) for j, s in enumerate(allowed)])
            if lists is not None:
                groups.append(lists)
    total = sum(math.prod(len(lst) for lst in lists) for lists in groups)
    if total > limit:
        return STATUS_TOO_MANY, _EMPTY
    if total == 0:
        return STATUS_NO_CANDIDATE, _EMPTY
    hands = np.concatenate([_cartesian(allowed, lists) for lists in groups])
    _, first = np.unique(hands @ _POW5, return_index=True)
    hands = hands[np.sort(first)]
    hands[:, win_index] -= 1
    hands.setflags(write=False)
    return STATUS_COMPLETE, hands


def enumerate_hidden_hands(
    win_index: int,
    fixed_melds: int,
    void_suit: str | None,
    unseen: tuple[int, ...],
    limit: int = ENUM_LIMIT,
    floor: tuple[int, ...] | None = None,
) -> tuple[str, np.ndarray]:
    """枚举胡牌者可能的暗手牌(不含胡牌张)。返回 (状态, 候选矩阵 (N,27))。

    unseen 是他每种牌最多能拿几张;floor 是他一定有的最少张数(如你换给他、还没出手的牌)。
    """
    allowed = [s for s in range(3) if void_suit is None or SUIT_ORDER[s] != void_suit]
    win_suit, _ = divmod(win_index, 9)
    if win_suit not in allowed or not 0 <= fixed_melds <= 4:
        return STATUS_NO_CANDIDATE, _EMPTY
    caps = list(unseen)
    caps[win_index] += 1  # 完整暗牌 = H + 亮出的胡牌张
    need = list(floor) if floor is not None else [0] * 27
    need[win_index] += 1  # 胡牌张所在花色必须含这张
    if any(need[t] for s in range(3) if s not in allowed for t in range(s * 9, (s + 1) * 9)):
        return STATUS_NO_CANDIDATE, _EMPTY  # 一定有的牌落在他的缺门里,不可能胡

    allowed_caps = tuple((s, tuple(caps[s * 9 : (s + 1) * 9])) for s in allowed)
    allowed_need = tuple((s, tuple(need[s * 9 : (s + 1) * 9])) for s in allowed)
    return _enumerate_hidden_hands_cached(win_index, fixed_melds, void_suit, allowed_caps, limit, allowed_need)


def _dp_suit_marginals(
    win_index: int,
    fixed_melds: int,
    void_suit: str | None,
    caps: tuple[int, ...],
    pool: np.ndarray,
    own_floor: np.ndarray,
    deduced_floor: np.ndarray,
) -> tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...]] | None:
    """分花色动态规划:在不展开跨花色笛卡尔积的情况下,线性时间计算精确边缘期望、持牌概率与交集下限。"""
    floor_arg = tuple(int(x) for x in deduced_floor) if deduced_floor.any() else None
    built = _build_suit_groups(win_index, fixed_melds, void_suit, caps, floor_arg)
    if built is None:
        return None
    allowed, groups = built
    if not groups:
        return None

    win_suit, win_rank = divmod(win_index, 9)
    pool_by_suit = {s: pool[s * 9 : (s + 1) * 9] for s in allowed}
    floor_by_suit = {s: own_floor[s * 9 : (s + 1) * 9] for s in allowed}

    # 按单门配置数组 id 缓存该门的 (Z, E_vec, H_vec, min_vec), 避免跨组重复算同一数组
    suit_stats_cache: dict[tuple[int, int], tuple[float, np.ndarray, np.ndarray, np.ndarray] | None] = {}

    def eval_suit(s: int, arr: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray] | None:
        key = (s, id(arr))
        cached = suit_stats_cache.get(key)
        if cached is not None or key in suit_stats_cache:
            return cached
        # 转成暗手张数(扣除亮出的胡牌张)
        if s == win_suit:
            hidden_arr = arr.copy()
            hidden_arr[:, win_rank] -= 1
        else:
            hidden_arr = arr
        need_arr = np.maximum(hidden_arr - floor_by_suit[s][None, :], 0)
        u_s = pool_by_suit[s]
        # 若某张牌需求超过 pool, C(u, k) 会是 0
        if (need_arr > u_s[None, :]).any(axis=1).all():
            suit_stats_cache[key] = None
            return None
        valid_mask = ~(need_arr > u_s[None, :]).any(axis=1)
        valid_hidden = hidden_arr[valid_mask]
        valid_need = need_arr[valid_mask]
        w = _COMB[u_s[None, :], valid_need].prod(axis=1)
        nz = w > 0
        if not nz.any():
            suit_stats_cache[key] = None
            return None
        w = w[nz]
        valid_hidden = valid_hidden[nz]
        z = float(w.sum())
        e_vec = w @ valid_hidden
        h_vec = w @ (valid_hidden >= 1)
        m_vec = valid_hidden.min(axis=0)
        res = (z, e_vec, h_vec, m_vec)
        suit_stats_cache[key] = res
        return res

    total_z = 0.0
    total_e = np.zeros(27, dtype=np.float64)
    total_h = np.zeros(27, dtype=np.float64)
    certain_min = np.full(27, 4, dtype=np.int64)
    has_valid_group = False

    for lists in groups:
        stats = [eval_suit(s, arr) for s, arr in zip(allowed, lists)]
        if any(st is None for st in stats):
            continue
        has_valid_group = True
        zs = [st[0] for st in stats]  # type: ignore[index]
        z_group = math.prod(zs)
        total_z += z_group
        for j, (s, st) in enumerate(zip(allowed, stats)):
            _, e_vec, h_vec, m_vec = st  # type: ignore[misc]
            other_z = math.prod(zs[k] for k in range(len(allowed)) if k != j)
            sl = slice(s * 9, (s + 1) * 9)
            total_e[sl] += e_vec * other_z
            total_h[sl] += h_vec * other_z
            certain_min[sl] = np.minimum(certain_min[sl], m_vec)

    if not has_valid_group or total_z <= 0.0:
        return None

    for s in range(3):
        if s not in allowed:
            certain_min[s * 9 : (s + 1) * 9] = 0

    certain_out = tuple(max(int(deduced_floor[t]), int(certain_min[t])) for t in range(27))
    expected_out = tuple(float(x / total_z) for x in total_e)
    hold_out = tuple(min(1.0, max(0.0, float(x / total_z))) for x in total_h)
    return certain_out, expected_out, hold_out


def _ways(unseen, hands: np.ndarray) -> np.ndarray:
    """从未现的牌里挑出每手牌的方法数:每种牌 C(未现张数, 用量) 相乘。"""
    u = np.asarray(unseen, dtype=np.int64)
    return _COMB[u[None, :], hands].prod(axis=1)


def _build(
    seat,
    tile,
    hidden_count,
    cands: np.ndarray,
    raw_weights: np.ndarray,
    joint: bool,
    cannot: tuple[int, ...] = (),
    win_range: tuple[int, int] | None = None,
) -> WinnerInference:
    keep = raw_weights > 0
    if not keep.any():
        return WinnerInference(seat, tile, hidden_count, STATUS_NO_CANDIDATE, cannot=cannot, win_range=win_range)
    cands = cands[keep]
    weights = raw_weights[keep] / raw_weights[keep].sum()
    return WinnerInference(
        seat,
        tile,
        hidden_count,
        STATUS_COMPLETE,
        cands,
        weights,
        joint,
        tuple(int(x) for x in cands.min(axis=0)),
        tuple(float(x) for x in weights @ cands),
        tuple(float(x) for x in weights @ (cands >= 1)),
        cannot,
        win_range,
    )


def _proportional_expected(
    hidden_count: int,
    void_suit: str | None,
    pool: np.ndarray,
    floor: np.ndarray,
    cannot: tuple[int, ...] = (),
) -> tuple[float, ...]:
    """组合未展开时的退路:一定有的牌照算,其余按随机部分的张数均摊(只在非缺门花色里摊)。

    cannot 里的牌已经证明他手里放不进,不能再参与均摊 —— 否则余牌表会给他留一份不该有的期望。
    """
    allowed = [0 if void_suit is not None and SUIT_ORDER[t // 9] == void_suit else float(pool[t]) for t in range(27)]
    for t in cannot:
        allowed[t] = 0.0
    total = sum(allowed)
    free = max(0, hidden_count - int(floor.sum()))
    if total <= 0:
        return tuple(float(x) for x in floor)
    return tuple(float(floor[t]) + free * count / total for t, count in enumerate(allowed))


def _chow_partners(base: int, r: int, caps) -> list[tuple[int, int]]:
    """胡牌张当顺子用时需要的另外两张,只按"外面还剩几张"判可不可得。"""
    out: list[tuple[int, int]] = []
    if r >= 2 and caps[base + r - 2] >= 1 and caps[base + r - 1] >= 1:
        out.append((base + r - 2, base + r - 1))
    if 1 <= r <= 7 and caps[base + r - 1] >= 1 and caps[base + r + 1] >= 1:
        out.append((base + r - 1, base + r + 1))
    if r <= 6 and caps[base + r + 1] >= 1 and caps[base + r + 2] >= 1:
        out.append((base + r + 1, base + r + 2))
    return out


def _deduce_from_win_tile(
    win_index: int,
    caps: tuple[int, ...],
    void_suit: str | None,
    own_floor: np.ndarray,
) -> tuple[np.ndarray, tuple[int, int] | None]:
    """确定档(Tier 1)数学推导: 胡牌张必须被消化,这一步与组合总数无关, > ENUM_LIMIT 也成立。

    两种情形:
    ① 同名牌在外面已经没了(caps[w]==1) -> 他手里不可能再有 w, w 只能凑顺子,
       那么所有合法顺子搭子的交集 100% 在他暗手里。
    ② 反过来, w 的顺子被断死(邻牌已绝) -> w 只能当将(再要 1 张)或刻子(再要 2 张),
       于是他暗手里一定还有 w。区间上界 = min(2, 外面剩几张),因为第 4 张只能杠不能成刻。

    返回 (推导出的"最少持有"数组, 胡牌张的张数区间)。
    """
    out = own_floor.copy()
    win_suit, r = divmod(win_index, 9)
    if void_suit is not None and SUIT_ORDER[win_suit] == void_suit:
        return out, None
    base = win_suit * 9
    extra = int(caps[win_index])  # 除亮出的那张之外,外面还能进他暗手的同名牌
    partners = _chow_partners(base, r, caps)
    if partners:
        if extra < 1:
            common = set(partners[0])
            for pair in partners[1:]:
                common &= set(pair)
            for t in common:
                if out[t] < 1:
                    out[t] = 1
        return out, None
    # 顺子断死:只能当将或刻子,暗手里的同名牌至少 1 张
    if extra >= 1:
        if out[win_index] < 1:
            out[win_index] = 1
        return out, (1, min(2, extra))
    return out, None


def _impossible_in_complete_hand(
    caps: tuple[int, ...],
    void_suit: str | None,
    own_floor: np.ndarray,
    win_index: int | None = None,
) -> tuple[int, ...]:
    """他一定没有的牌:完整胡牌型里每张牌只能落在顺子、刻子、将里。

    一张牌对外只剩 ≤1 张 -> 当不成将(要 2 张)、更当不成刻子;顺子搭子又被邻牌绝张断死
    -> 任何合法牌型都放不进它,所以它只可能在牌墙或未胡的对手手里。同样不依赖组合数。

    胡牌张要额外算 1 张:他手上已经亮出那一张了,外面再剩 1 张就能成将。
    """
    out: list[int] = []
    for s in range(3):
        if void_suit is not None and SUIT_ORDER[s] == void_suit:
            continue
        base = s * 9
        for r in range(9):
            t = base + r
            cap = int(caps[t]) + (1 if win_index is not None and t == win_index else 0)
            if cap <= 0 or own_floor[t] > 0:
                continue  # 已绝张由"已绝"另报;换牌确定的牌他确实有
            if cap >= 2:
                continue  # 还能当将
            if _chow_partners(base, r, caps):
                continue  # 还能凑顺子
            out.append(t)
    return tuple(out)


def infer_winners(
    state: AssistantState,
    counts: TileCounts,
    enum_limit: int = ENUM_LIMIT,
    joint_limit: int = JOINT_LIMIT,
    floors: dict[int, tuple[int, ...]] | None = None,
) -> list[WinnerInference]:
    """floors:各座位一定有的最少张数(来自换三张)。这些牌不参与随机分布,权重只算其余部分。"""
    unseen = np.asarray(counts.unseen, dtype=np.int64)
    floors = floors or {}
    zero = np.zeros(27, dtype=np.int64)
    base_floor_of = {seat: np.asarray(f, dtype=np.int64) for seat, f in floors.items()}

    # 确定档不动点传播: 多名已胡者中, 一人新锁定的必然持有牌会收紧其他人的 caps, 可能触发进一步收缩
    winner_seats = [r.seat for r in state.wins if r.seat != state.perspective]
    cur_certain_of: dict[int, np.ndarray] = {s: base_floor_of.get(s, zero).copy() for s in winner_seats}
    active_opp_floor = sum((f for s, f in base_floor_of.items() if s not in winner_seats), zero)

    pending = []
    for _pass in range(4):
        pending = []
        changed = False
        total_locked = active_opp_floor + sum(cur_certain_of.values(), zero)
        for record in state.wins:
            if record.seat == state.perspective:
                continue
            view = state.players[record.seat]
            own_floor = base_floor_of.get(record.seat, zero)
            known_self = cur_certain_of[record.seat]
            if record.tile is None:
                pending.append((record, view, STATUS_UNKNOWN_TILE, _EMPTY, own_floor, known_self, None, ()))
                continue
            other_locked = total_locked - known_self
            caps = tuple(int(x) for x in np.maximum(unseen - other_locked, 0))
            win_idx = tidx(record.tile)
            deduced_floor, win_range = _deduce_from_win_tile(win_idx, caps, view.void_suit, known_self)
            cannot = _impossible_in_complete_hand(caps, view.void_suit, known_self, win_idx)
            floor_arg = tuple(int(x) for x in deduced_floor) if deduced_floor.any() else None
            status, cands = enumerate_hidden_hands(win_idx, len(view.melds), view.void_suit, caps, enum_limit, floor_arg)
            if status == STATUS_COMPLETE and len(cands) > 0:
                # 若完整枚举得出更紧的确定下限, 更新 cur_certain_of 供下一轮传播
                tighter = np.maximum(deduced_floor, cands.min(axis=0))
            else:
                tighter = deduced_floor
            if (tighter > known_self).any():
                cur_certain_of[record.seat] = tighter
                changed = True
            pending.append((record, view, status, cands, own_floor, deduced_floor, win_range, cannot))
        if not changed or len(winner_seats) <= 1:
            break

    # 使用收敛后的锁定牌计算随机池
    total_floor = sum(base_floor_of.values(), zero)
    pool = np.maximum(unseen - total_floor, 0)

    # 为每位已胡家计算历史非缺门弃牌的行为似然权重(零泄漏: 仅用该已胡家的公开牌河)
    behav_by_seat: dict[int, np.ndarray] = {}
    for record, view, status, cands, _, _, _, _ in pending:
        if status == STATUS_COMPLETE and len(cands) > 0:
            ctxs = contexts_from_plain_discards(view.discards, view.discard_tsumogiri)
            behav_by_seat[record.seat] = hand_behavioral_weights(cands, ctxs, void_suit=view.void_suit)

    complete = [item for item in pending if item[2] == STATUS_COMPLETE]
    joint_weights: dict[int, np.ndarray] = {}
    if len(complete) == 2 and len(complete[0][3]) * len(complete[1][3]) <= joint_limit:
        (rec_a, _, _, a_hands, a_floor, _, _, _), (rec_b, _, _, b_hands, b_floor, _, _, _) = sorted(
            complete, key=lambda item: len(item[3])
        )
        # 只有"一定有"之外的部分是随机来的;仅保留至少一方可能用到的列以减少2-3倍内存带宽
        a_arr = a_hands - a_floor
        b_arr = b_hands - b_floor
        cols = np.where((a_arr.max(axis=0) > 0) | (b_arr.max(axis=0) > 0))[0]
        a_sub = a_arr[:, cols]
        b_sub = b_arr[:, cols]
        u_sub = pool[cols]
        behav_a = behav_by_seat.get(rec_a.seat, np.ones(len(a_sub), dtype=np.float64))
        behav_b = behav_by_seat.get(rec_b.seat, np.ones(len(b_sub), dtype=np.float64))
        base = _COMB[u_sub[None, :], a_sub].prod(axis=1) * behav_a
        wa = np.zeros(len(a_sub))
        wb = np.zeros(len(b_sub))
        for i in range(len(a_sub)):
            rest = u_sub - a_sub[i]  # 第一个人拿走后剩下的
            ok = (b_sub <= rest).all(axis=1)
            if not ok.any():
                continue
            weight = base[i] * (_COMB[rest[None, :], b_sub[ok]].prod(axis=1) * behav_b[ok])
            wa[i] = weight.sum()
            wb[ok] += weight
        joint_weights[rec_a.seat] = wa
        joint_weights[rec_b.seat] = wb

    results: list[WinnerInference] = []
    for record, view, status, cands, own_floor, deduced_floor, win_range, cannot in pending:
        if status == STATUS_COMPLETE:
            joint = record.seat in joint_weights
            if joint:
                weights = joint_weights[record.seat]
            else:
                behav = behav_by_seat.get(record.seat, np.ones(len(cands), dtype=np.float64))
                weights = _ways(pool, cands - own_floor) * behav
            results.append(
                _build(record.seat, record.tile, view.hidden_count, cands, weights, joint, cannot, win_range)
            )
        elif status == STATUS_TOO_MANY and record.tile is not None:
            # 组合超过 ENUM_LIMIT 时用分花色 DP 算精确边缘期望、持牌概率与交集必然持有张数
            other_certain = sum(
                (cur_certain_of[s] for s in winner_seats if s != record.seat),
                active_opp_floor,
            )
            dp_caps = tuple(int(x) for x in np.maximum(unseen - other_certain, 0))
            dp_pool = np.maximum(unseen - other_certain - own_floor, 0)
            dp_res = _dp_suit_marginals(
                tidx(record.tile),
                len(view.melds),
                view.void_suit,
                dp_caps,
                dp_pool,
                own_floor,
                deduced_floor,
            )
            if dp_res is not None:
                dp_certain, dp_expected, dp_hold = dp_res
                results.append(
                    WinnerInference(
                        record.seat,
                        record.tile,
                        view.hidden_count,
                        STATUS_TOO_MANY,
                        certain=dp_certain,
                        expected=dp_expected,
                        hold_prob=dp_hold,
                        cannot=cannot,
                        win_range=win_range,
                    )
                )
            else:
                extra_deduced = np.maximum(deduced_floor - own_floor, 0)
                pool_adj = np.maximum(pool - extra_deduced, 0)
                results.append(
                    WinnerInference(
                        record.seat,
                        record.tile,
                        view.hidden_count,
                        status,
                        certain=tuple(int(x) for x in deduced_floor),
                        expected=_proportional_expected(
                            view.hidden_count, view.void_suit, pool_adj, deduced_floor, cannot
                        ),
                        cannot=cannot,
                        win_range=win_range,
                    )
                )
        else:
            extra_deduced = np.maximum(deduced_floor - own_floor, 0)
            pool_adj = np.maximum(pool - extra_deduced, 0)
            results.append(
                WinnerInference(
                    record.seat,
                    record.tile,
                    view.hidden_count,
                    status,
                    certain=tuple(int(x) for x in deduced_floor),
                    expected=_proportional_expected(
                        view.hidden_count, view.void_suit, pool_adj, deduced_floor, cannot
                    ),
                    cannot=cannot,
                    win_range=win_range,
                )
            )
    return results
