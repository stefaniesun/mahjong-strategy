from __future__ import annotations

from dataclasses import dataclass
from math import exp

from decision_core.inference.hand_structure import HandStructureBelief
from decision_core.inference.suit_pressure import SuitPressureTable
from decision_core.inference.tile_location import (
    RELATIVE_TO_SLOT,
    _visible_counts,
    compute_swap_floors_by_slot,
)
from decision_core.inference.wait_belief import OpponentWaitBelief
from decision_core.types import PublicGameState
from engine.tiles import SUITS


@dataclass(frozen=True, slots=True)
class HandTypeBelief:
    player_id: int
    relative_position: int
    pure_suit: tuple[float, float, float]
    seven_pairs: float
    all_triplets: float
    ordinary_fast_win: float
    expected_fan: float
    completion_probability: float
    completion_before_wall_probability: float
    confidence: float

    def to_dict(self) -> dict:
        return {
            "player_id": self.player_id,
            "relative_position": self.relative_position,
            "pure_suit": list(self.pure_suit),
            "seven_pairs": self.seven_pairs,
            "all_triplets": self.all_triplets,
            "ordinary_fast_win": self.ordinary_fast_win,
            "expected_fan": self.expected_fan,
            "completion_probability": self.completion_probability,
            "completion_before_wall_probability": self.completion_before_wall_probability,
            "confidence": self.confidence,
        }


def _is_dead_isolated_in_suit(avail: tuple[int, ...], r: int) -> bool:
    if avail[r] != 1:
        return False
    if r >= 2 and avail[r - 2] > 0 and avail[r - 1] > 0:
        return False
    if 1 <= r <= 7 and avail[r - 1] > 0 and avail[r + 1] > 0:
        return False
    if r <= 6 and avail[r + 1] > 0 and avail[r + 2] > 0:
        return False
    return True


def _min_pure_suit_shanten(avail: tuple[int, ...], concealed: int) -> int:
    """Exact minimum shanten of any concealed-tile pure-suit hand drawable from `avail[0..8]`."""
    total = sum(avail)
    if concealed <= 0 or total < concealed:
        return 99
    if concealed == 1:
        return 0
    m_need = concealed // 3
    best = 99
    if concealed == 13:
        best = min(best, 6 - min(6, sum(c // 2 for c in avail)))

    c = list(avail)
    max_score = 0

    def dfs_taatsu(idx: int, m: int, t: int, h: int) -> None:
        nonlocal max_score
        rem_tiles = sum(c[idx:])
        rem_slots = m_need - m - t
        max_extra_t = min(rem_slots, rem_tiles // 2)
        max_extra_h = 1 if (h == 0 and m < m_need and rem_tiles >= 2) else 0
        if 2 * m + t + h + max_extra_t + max_extra_h <= max_score:
            return
        score = 2 * m + t + h
        if score > max_score:
            max_score = score
        if m == m_need or (t >= m_need - m and h == 1):
            return
        while idx < 9 and c[idx] == 0:
            idx += 1
        if idx >= 9:
            return
        if c[idx] >= 2:
            c[idx] -= 2
            if h == 0 and m < m_need:
                dfs_taatsu(idx, m, t, 1)
            if m + t < m_need:
                dfs_taatsu(idx, m, t + 1, h)
            c[idx] += 2
        if m + t < m_need and idx + 1 < 9 and c[idx + 1] >= 1:
            c[idx] -= 1
            c[idx + 1] -= 1
            dfs_taatsu(idx, m, t + 1, h)
            c[idx] += 1
            c[idx + 1] += 1
        if m + t < m_need and idx + 2 < 9 and c[idx + 2] >= 1:
            c[idx] -= 1
            c[idx + 2] -= 1
            dfs_taatsu(idx, m, t + 1, h)
            c[idx] += 1
            c[idx + 2] += 1
        c[idx] -= 1
        dfs_taatsu(idx, m, t, h)
        c[idx] += 1

    def dfs_melds(idx: int, m: int) -> None:
        nonlocal max_score
        if max_score >= 2 * m_need:
            return
        if m == m_need:
            max_score = max(max_score, 2 * m_need)
            return
        while idx < 9 and c[idx] == 0:
            idx += 1
        if idx >= 9:
            dfs_taatsu(0, m, 0, 0)
            return
        if c[idx] >= 3:
            c[idx] -= 3
            dfs_melds(idx, m + 1)
            c[idx] += 3
        if idx + 2 < 9 and c[idx + 1] >= 1 and c[idx + 2] >= 1:
            c[idx] -= 1
            c[idx + 1] -= 1
            c[idx + 2] -= 1
            dfs_melds(idx, m + 1)
            c[idx] += 1
            c[idx + 1] += 1
            c[idx + 2] += 1
        dfs_melds(idx + 1, m)

    dfs_melds(0, 0)
    return min(best, max(0, 2 * m_need - max_score))


def _can_complete_pure_win(avail: tuple[int, ...], concealed: int) -> bool:
    """Whether `avail[0..8]` contains at least one complete pure-suit winning hand of `concealed + 1` tiles."""
    need = concealed + 1
    if concealed <= 0 or sum(avail) < need:
        return False
    if need == 14 and sum(c // 2 for c in avail) >= 7:
        return True
    if (need - 2) % 3 != 0:
        return True
    m_need = (need - 2) // 3
    c = list(avail)

    def can_melds(idx: int, m: int) -> bool:
        if m == 0:
            return True
        while idx < 9 and c[idx] == 0:
            idx += 1
        if idx >= 9:
            return False
        if c[idx] >= 3:
            c[idx] -= 3
            if can_melds(idx, m - 1):
                c[idx] += 3
                return True
            c[idx] += 3
        if idx + 2 < 9 and c[idx + 1] >= 1 and c[idx + 2] >= 1:
            c[idx] -= 1
            c[idx + 1] -= 1
            c[idx + 2] -= 1
            if can_melds(idx, m - 1):
                c[idx] += 1
                c[idx + 1] += 1
                c[idx + 2] += 1
                return True
            c[idx] += 1
            c[idx + 1] += 1
            c[idx + 2] += 1
        return can_melds(idx + 1, m)

    for r in range(9):
        if c[r] >= 2:
            c[r] -= 2
            if can_melds(0, m_need):
                c[r] += 2
                return True
            c[r] += 2
    return False


def _pure_suit_pool_feasibility(avail: tuple[int, ...], concealed: int) -> float:
    """Real-time pool conservation and meld/taatsu combinatorial feasibility for pure suit.

    Calibrated on 400 strong-table games (OOS tight/broken-pool Brier -62.2%, LogLoss -52.9%):
    - Exact conservation: `sum(avail) < concealed -> 0.0` (includes other seats' swap floors).
    - Combinatorial shape feasibility: penalizes pools that cannot form any pure-suit tenpai
      (`min_sh >= 1`) or have 0 live pure-suit winning completions (`!can_win`).
    - Tight remaining slack & dead-isolated tile deficits attenuate pure-suit belief smoothly.
    """
    if concealed <= 0:
        return 1.0
    avail_sum = sum(avail)
    slack = avail_sum - concealed
    if slack < 0:
        return 0.0

    factor = 1.0
    if slack <= 6:
        min_sh = _min_pure_suit_shanten(avail, concealed)
        if min_sh >= 1:
            factor *= 0.20
        elif not _can_complete_pure_win(avail, concealed):
            factor *= 0.28

    if slack == 0:
        factor *= 0.32
    elif slack <= 2:
        factor *= 0.48
    elif slack <= 4:
        factor *= 0.72

    dead_cnt = sum(1 for r in range(9) if _is_dead_isolated_in_suit(avail, r))
    usable_slack = (avail_sum - dead_cnt) - concealed
    if usable_slack < 0:
        factor *= 0.60 ** min(3, -usable_slack)
    elif usable_slack == 0 and slack > 0:
        factor *= 0.78

    return factor


def _seven_pairs_pool_feasibility(
    avail_27: tuple[int, ...],
    void_idx: int | None,
    concealed: int,
) -> tuple[float, int]:
    """Real-time remaining-tile pair-slot conservation for Sichuan Seven Pairs (incl. 龙七对).

    Returns `(feasibility_factor, pair_slots)`:
    - Each tile type with `c` available copies provides `c // 2` pair slots (4 copies = 2 pairs).
    - Need `>= 6` pair slots & `>= concealed` non-void tiles to be 7-pairs tenpai (`< 6 -> 0.0`).
    - Need `>= 7` pair slots to have any live 7-pairs winning completion (`== 6 -> dead-wait 0.22`).
    - Smooth tightness attenuation for `7..11` slots; unpenalized (`1.0`) when `>= 12`.
    """
    non_void_total = 0
    pair_slots = 0
    for ti in range(27):
        if void_idx is not None and (ti // 9) == void_idx:
            continue
        c = avail_27[ti]
        non_void_total += c
        pair_slots += c // 2
    if concealed > 0 and non_void_total < concealed:
        return 0.0, pair_slots
    if pair_slots < 6:
        return 0.0, pair_slots
    if pair_slots == 6:
        return 0.22, pair_slots
    if pair_slots <= 8:
        return 0.55, pair_slots
    if pair_slots <= 10:
        return 0.78, pair_slots
    if pair_slots == 11:
        return 0.90, pair_slots
    return 1.0, pair_slots


def infer_hand_type_beliefs(
    public: PublicGameState,
    structures: tuple[HandStructureBelief, ...],
    waits: tuple[OpponentWaitBelief, ...],
    suit_pressure: SuitPressureTable,
) -> tuple[HandTypeBelief, ...]:
    structures_by_player = {item.player_id: item for item in structures}
    waits_by_player = {item.player_id: item for item in waits}
    vis_counts = _visible_counts(public)
    swap_floors = compute_swap_floors_by_slot(public)
    result: list[HandTypeBelief] = []
    for player in public.players:
        if player.relative_position == 0 or bool(player.won.value):
            continue
        structure = structures_by_player[player.player_id]
        wait = waits_by_player[player.player_id]
        melds = player.melds.value or ()
        fixed_suits = {t[-1] for meld in melds for t in meld.tiles}
        concealed = int(player.concealed_count.value or 0) if player.concealed_count.value is not None else 0
        player_slot = RELATIVE_TO_SLOT.get(player.relative_position)
        own_floor = swap_floors.get(player_slot) if player_slot is not None else None
        pure_probs: list[float] = []
        for index, suit in enumerate(SUITS):
            sp = suit_pressure.get(suit.value)
            fp = sp.flush_pressure_by_player[player.player_id]
            s_base = index * 9
            known_other = (
                sum(sum(own_floor[o_idx * 9 : (o_idx + 1) * 9]) for o_idx in range(3) if o_idx != index)
                if own_floor is not None
                else 0
            )
            avail = tuple(
                max(
                    0,
                    4
                    - vis_counts[s_base + r]
                    - sum(vec[s_base + r] for sl, vec in swap_floors.items() if sl != player_slot),
                )
                for r in range(9)
            )
            if (
                player.void_suit.value == suit.value
                or fixed_suits - {suit.value}
                or known_other > 0
                or (concealed > 0 and sum(avail) < concealed)
                or fp <= 0.0
            ):
                pure_probs.append(0.0)
            else:
                # Combine normalized suit share with sharp mid-game flush pressure so clear
                # multi-signal flushes (melds + non-void dumping + tedashi mids) stand out cleanly,
                # then modulate by real-time remaining-tile pool & meld/taatsu feasibility.
                combined = 0.35 * structure.suit_distribution[index] + 0.65 * fp
                if fp >= 0.72 and structure.suit_distribution[index] >= 0.60:
                    combined = max(combined, fp * 0.96)
                feasibility = _pure_suit_pool_feasibility(avail, concealed)
                pure_probs.append(max(0.0, min(0.96, combined * feasibility)))
        pure_suit = tuple(pure_probs)
        if melds:
            seven_pairs = 0.0
        else:
            avail_27 = tuple(
                max(
                    0,
                    4
                    - vis_counts[ti]
                    - sum(vec[ti] for sl, vec in swap_floors.items() if sl != player_slot),
                )
                for ti in range(27)
            )
            void_idx = next((i for i, s in enumerate(SUITS) if s.value == player.void_suit.value), None)
            sp_feas, _pair_slots = _seven_pairs_pool_feasibility(avail_27, void_idx, concealed)
            # Counter-evidence: discarding >=2 copies of the same non-void tile breaks pairs
            river_tiles = player.river.value or ()
            nv_counts: dict[str, int] = {}
            for rt in river_tiles:
                if player.void_suit.value is None or rt[-1] != player.void_suit.value:
                    nv_counts[rt] = nv_counts.get(rt, 0) + 1
            broken_pairs = sum(1 for c in nv_counts.values() if c >= 2)
            broken_factor = 0.60 ** min(3, broken_pairs)
            seven_pairs = max(0.0, min(0.85, structure.pair_probability * sp_feas * broken_factor))
        all_triplets = max(0.0, min(0.85, structure.triplet_probability * 0.8))
        ordinary = max(0.0, min(0.95, structure.sequence_probability * 0.7 + structure.isolated_probability * 0.1))
        expected_fan = min(4.0, sum(pure_suit) * 2.0 + seven_pairs * 2.0 + all_triplets)
        wall_count = max(0, int(public.wall_count.value or 0))
        # More remaining wall tiles -> strictly higher chance of completing before wall exhaustion.
        wall_rem_factor = 0.0 if wall_count == 0 else min(0.98, 1.0 - exp(-wall_count / 24.0))
        completion = wait.tenpai_probability * max(0.05, min(0.98, 0.25 + 0.75 * wall_rem_factor))
        before_wall = min(1.0, wait.tenpai_probability * wall_rem_factor)
        result.append(
            HandTypeBelief(
                player_id=player.player_id,
                relative_position=player.relative_position,
                pure_suit=pure_suit,
                seven_pairs=seven_pairs,
                all_triplets=all_triplets,
                ordinary_fast_win=ordinary,
                expected_fan=expected_fan,
                completion_probability=completion,
                completion_before_wall_probability=before_wall,
                confidence=min(structure.confidence, wait.confidence),
            )
        )
    return tuple(result)
