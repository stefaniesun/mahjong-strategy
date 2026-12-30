from __future__ import annotations

from dataclasses import dataclass
from math import exp

from decision_core.inference.opponent_evidence import OpponentDiscardEvidence
from decision_core.inference.suit_pressure import SuitPressureTable
from decision_core.inference.tile_location import (
    RELATIVE_TO_SLOT,
    _visible_counts,
    compute_swap_floors_by_slot,
)
from decision_core.types import PublicGameState
from engine.tiles import SUITS


@dataclass(frozen=True, slots=True)
class HandStructureBelief:
    player_id: int
    relative_position: int
    concealed_count: int
    suit_distribution: tuple[float, float, float]
    pair_probability: float
    triplet_probability: float
    sequence_probability: float
    isolated_probability: float
    structure_paths: tuple[str, ...]
    confidence: float

    def to_dict(self) -> dict:
        return {
            "player_id": self.player_id,
            "relative_position": self.relative_position,
            "concealed_count": self.concealed_count,
            "suit_distribution": list(self.suit_distribution),
            "pair_probability": self.pair_probability,
            "triplet_probability": self.triplet_probability,
            "sequence_probability": self.sequence_probability,
            "isolated_probability": self.isolated_probability,
            "structure_paths": list(self.structure_paths),
            "confidence": self.confidence,
        }


def infer_hand_structures(
    public: PublicGameState,
    suit_pressure: SuitPressureTable,
    evidence: tuple[OpponentDiscardEvidence, ...],
) -> tuple[HandStructureBelief, ...]:
    from decision_core.inference.hand_type_belief import _pure_suit_pool_feasibility

    by_player = {item.player_id: item for item in evidence}
    vis_counts = _visible_counts(public)
    swap_floors = compute_swap_floors_by_slot(public)
    result: list[HandStructureBelief] = []
    for player in public.players:
        if player.relative_position == 0 or bool(player.won.value):
            continue
        item = by_player[player.player_id]
        fixed_suits = {t[-1] for meld in player.melds.value or () for t in meld.tiles}
        concealed = int(player.concealed_count.value or 0) if player.concealed_count.value is not None else 0
        player_slot = RELATIVE_TO_SLOT.get(player.relative_position)
        own_floor = swap_floors.get(player_slot) if player_slot is not None else None
        known_by_suit = (
            [sum(own_floor[i * 9 : (i + 1) * 9]) for i in range(3)]
            if own_floor is not None
            else [0, 0, 0]
        )
        known_total = min(concealed, sum(known_by_suit)) if concealed > 0 else 0
        weights: list[float] = []
        paths: list[str] = []
        for index, suit in enumerate(SUITS):
            pressure = suit_pressure.get(suit.value).flush_pressure_by_player[player.player_id]
            void = player.void_suit.value == suit.value
            weight = pressure * (0.15 if void else 1.0)
            weights.append(max(0.01, weight))
            known_other = sum(known_by_suit[o_i] for o_i in range(3) if o_i != index)
            if pressure >= 0.62 and not void and not fixed_suits - {suit.value} and known_other == 0:
                s_base = index * 9
                avail = tuple(
                    max(
                        0,
                        4
                        - vis_counts[s_base + r]
                        - sum(vec[s_base + r] for sl, vec in swap_floors.items() if sl != player_slot),
                    )
                    for r in range(9)
                )
                if pressure * _pure_suit_pool_feasibility(avail, concealed) >= 0.45:
                    paths.append(f"pure_suit_{suit.value}")
        total = sum(weights)
        if concealed > 0 and known_total > 0:
            rem_slots = max(0, concealed - known_total)
            raw_dist = [
                min(concealed, known_by_suit[i]) + rem_slots * (weights[i] / total)
                for i in range(3)
            ]
            raw_sum = max(1e-9, sum(raw_dist))
            distribution = tuple(x / raw_sum for x in raw_dist)
        else:
            distribution = tuple(weight / total for weight in weights)
        meld_count = len(player.melds.value or ()) if player.melds.value is not None else 0
        if meld_count == 0:
            void_s = player.void_suit.value
            if item.discard_contexts:
                nv_tiles = [c.tile for c in item.discard_contexts if void_s is None or c.tile[-1] != void_s]
            else:
                nv_tiles = [t for t in (player.river.value or ()) if void_s is None or t[-1] != void_s]
            nv_cnt = min(10, len(nv_tiles))
            nv_mid = min(4, sum(1 for t in nv_tiles if t[:-1] in ("4", "5", "6")))
            early_mid = 1.0 if any(t[:-1] in ("4", "5", "6") for t in nv_tiles[:2]) else 0.0
            z_sp = -3.57 + 0.26 * nv_cnt + 0.52 * nv_mid + 0.71 * early_mid
            pair_probability = max(0.01, min(0.85, 1.0 / (1.0 + exp(-max(-20.0, min(20.0, z_sp))))))
        else:
            pair_probability = min(0.40, 0.10 + 0.06 * meld_count)
        triplet_probability = min(1.0, 0.10 + 0.12 * meld_count + 0.08 * item.repeated_tile_count)
        sequence_probability = max(0.0, min(1.0, 0.62 - 0.08 * meld_count - 0.04 * item.repeated_tile_count))
        isolated_probability = max(0.0, min(1.0, 0.45 - 0.03 * item.discard_count))
        if pair_probability >= 0.25 and not meld_count:
            paths.append("seven_pairs_candidate")
        if triplet_probability >= 0.42:
            paths.append("all_triplets_candidate")
        if not paths:
            paths.append("standard_shape_candidate")
        result.append(
            HandStructureBelief(
                player_id=player.player_id,
                relative_position=player.relative_position,
                concealed_count=int(player.concealed_count.value or 0),
                suit_distribution=distribution,
                pair_probability=pair_probability,
                triplet_probability=triplet_probability,
                sequence_probability=sequence_probability,
                isolated_probability=isolated_probability,
                structure_paths=tuple(sorted(set(paths))),
                confidence=min(item.confidence, 0.65),
            )
        )
    return tuple(result)
