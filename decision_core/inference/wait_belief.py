from __future__ import annotations

from dataclasses import dataclass

from decision_core.inference.hand_structure import HandStructureBelief
from decision_core.inference.opponent_evidence import OpponentDiscardEvidence
from decision_core.inference.tile_location import TileLocationBelief
from decision_core.types import PublicGameState
from engine.tiles import SUITS, Tile, tile_to_str


@dataclass(frozen=True, slots=True)
class WaitPattern:
    waits: tuple[str, ...]
    probability: float
    evidence: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"waits": list(self.waits), "probability": self.probability, "evidence": list(self.evidence)}


@dataclass(frozen=True, slots=True)
class OpponentWaitBelief:
    player_id: int
    relative_position: int
    tenpai_probability: float
    changed_wait_probability: float
    tile_probabilities: tuple[float, ...]
    patterns: tuple[WaitPattern, ...]
    confidence: float

    def to_dict(self) -> dict:
        return {
            "player_id": self.player_id,
            "relative_position": self.relative_position,
            "tenpai_probability": self.tenpai_probability,
            "changed_wait_probability": self.changed_wait_probability,
            "tile_probabilities": list(self.tile_probabilities),
            "patterns": [pattern.to_dict() for pattern in self.patterns],
            "confidence": self.confidence,
        }


def infer_wait_beliefs(
    public: PublicGameState,
    structures: tuple[HandStructureBelief, ...],
    evidence: tuple[OpponentDiscardEvidence, ...],
    tile_locations: tuple[TileLocationBelief, ...],
) -> tuple[OpponentWaitBelief, ...]:
    structures_by_player = {item.player_id: item for item in structures}
    evidence_by_player = {item.player_id: item for item in evidence}
    locations = {item.tile_index: item for item in tile_locations}
    result: list[OpponentWaitBelief] = []
    for player in public.players:
        if player.relative_position == 0 or bool(player.won.value):
            continue
        structure = structures_by_player[player.player_id]
        river_evidence = evidence_by_player[player.player_id]
        discard_count = river_evidence.discard_count
        tenpai = min(0.92, max(0.03, 0.05 + discard_count * 0.045 + len(player.melds.value or ()) * 0.06))
        if public.wall_count.value is not None and public.wall_count.value <= 24:
            tenpai = min(0.96, tenpai + 0.08)
        tile_scores: list[float] = []
        discard_counts = river_evidence.tile_discard_counts
        for index in range(27):
            tile = Tile.from_index(index)
            if player.void_suit.value == tile.suit.value:
                tile_scores.append(0.0)
                continue
            location = locations[index]
            remaining = max(0.0, float(location.unresolved_count))
            suit_weight = structure.suit_distribution[SUITS.index(tile.suit)]
            # Genbutsu / own-discard evidence: a player who already discarded tile T
            # is far less likely to be waiting on T (soft decay, never hard zero because
            # Sichuan Mahjong allows wait-changes without permanent furiten).
            discarded = discard_counts[index] if index < len(discard_counts) else 0
            discard_factor = max(0.02, 0.12 ** discarded) if discarded > 0 else 1.0
            tile_scores.append(remaining * (0.25 + suit_weight) * discard_factor)
        total = sum(tile_scores)
        probabilities = tuple(score / total * tenpai for score in tile_scores) if total else (0.0,) * 27
        changed = min(
            0.9,
            max(
                river_evidence.wait_change_signal,
                river_evidence.repeated_tile_count * 0.12 + max(0, discard_count - 7) * 0.025,
            ),
        )
        ranked = sorted(range(27), key=lambda index: probabilities[index], reverse=True)
        patterns = tuple(
            WaitPattern(
                waits=tuple(tile_to_str(Tile.from_index(index)) for index in ranked[start : start + 2]),
                probability=min(1.0, sum(probabilities[index] for index in ranked[start : start + 2])),
                evidence=(
                    "tile availability prior",
                    "opponent suit structure",
                    "discard mode and change-point evidence",
                ),
            )
            for start in range(0, min(4, len(ranked)), 2)
        )
        result.append(
            OpponentWaitBelief(
                player_id=player.player_id,
                relative_position=player.relative_position,
                tenpai_probability=tenpai,
                changed_wait_probability=changed,
                tile_probabilities=probabilities,
                patterns=patterns,
                confidence=min(0.6, structure.confidence),
            )
        )
    return tuple(result)
