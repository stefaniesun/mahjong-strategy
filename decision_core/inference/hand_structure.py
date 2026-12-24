from __future__ import annotations

from dataclasses import dataclass

from decision_core.inference.opponent_evidence import OpponentDiscardEvidence
from decision_core.inference.suit_pressure import SuitPressureTable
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
    by_player = {item.player_id: item for item in evidence}
    result: list[HandStructureBelief] = []
    for player in public.players:
        if player.relative_position == 0 or bool(player.won.value):
            continue
        item = by_player[player.player_id]
        fixed_suits = {t[-1] for meld in player.melds.value or () for t in meld.tiles}
        weights: list[float] = []
        paths: list[str] = []
        for index, suit in enumerate(SUITS):
            pressure = suit_pressure.get(suit.value).flush_pressure_by_player[player.player_id]
            void = player.void_suit.value == suit.value
            weight = pressure * (0.15 if void else 1.0)
            weights.append(max(0.01, weight))
            if pressure >= 0.62 and not void and not fixed_suits - {suit.value}:
                paths.append(f"pure_suit_{suit.value}")
        total = sum(weights)
        distribution = tuple(weight / total for weight in weights)
        meld_count = len(player.melds.value or ()) if player.melds.value is not None else 0
        pair_probability = min(1.0, 0.12 + 0.08 * max(0, 7 - item.discard_count) + 0.04 * meld_count)
        triplet_probability = min(1.0, 0.10 + 0.12 * meld_count + 0.08 * item.repeated_tile_count)
        sequence_probability = max(0.0, min(1.0, 0.62 - 0.08 * meld_count - 0.04 * item.repeated_tile_count))
        isolated_probability = max(0.0, min(1.0, 0.45 - 0.03 * item.discard_count))
        if pair_probability >= 0.45 and not meld_count:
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
