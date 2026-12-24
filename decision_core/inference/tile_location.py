from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from decision_core.types import ObservationStatus, PublicGameState
from engine.tiles import SUITS, Tile, tile_to_str


LOCATION_ORDER = ("wall", "next", "across", "previous")


@dataclass(frozen=True, slots=True)
class TileLocationBelief:
    tile_index: int
    tile: str
    visible_count: int
    unresolved_count: int
    probabilities: Mapping[str, float]
    status: ObservationStatus
    confidence: float
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not 0 <= self.tile_index < 27:
            raise ValueError("tile index must be in 0..26")
        if not 0 <= self.visible_count <= 4:
            raise ValueError("visible count must be in 0..4")
        if not 0 <= self.unresolved_count <= 4:
            raise ValueError("unresolved count must be in 0..4")
        if set(self.probabilities) != set(LOCATION_ORDER):
            raise ValueError("tile location probabilities must contain every location")
        if any(not 0.0 <= value <= 1.0 for value in self.probabilities.values()):
            raise ValueError("tile location probabilities must be in [0, 1]")
        if self.unresolved_count > 0 and abs(sum(self.probabilities.values()) - 1.0) > 1e-6:
            raise ValueError("unresolved tile location probabilities must sum to one")

    def to_dict(self) -> dict:
        return {
            "tile_index": self.tile_index,
            "tile": self.tile,
            "visible_count": self.visible_count,
            "unresolved_count": self.unresolved_count,
            "probabilities": dict(self.probabilities),
            "status": self.status.value,
            "confidence": self.confidence,
            "evidence": list(self.evidence),
        }


def infer_tile_location_beliefs(public: PublicGameState) -> tuple[TileLocationBelief, ...]:
    """Infer unresolved tile locations from public counts and dingque slots.

    This is a conservative prior. It never claims an exact opponent holding.
    Later opponent-hand inference can update the same structured objects with
    evidence from discard sequences and candidate hand shapes.
    """

    visible = _visible_counts(public)
    hidden_slots = _hidden_slots(public)
    result: list[TileLocationBelief] = []
    for index in range(27):
        tile = Tile.from_index(index)
        visible_count = min(4, visible[index])
        unresolved = max(0, 4 - visible_count)
        if unresolved == 0:
            probabilities = {location: 0.0 for location in LOCATION_ORDER}
            status = ObservationStatus.OBSERVED
            confidence = 1.0
            evidence = ("four copies are visible",)
        elif not hidden_slots:
            probabilities = {location: 0.25 for location in LOCATION_ORDER}
            status = ObservationStatus.UNKNOWN
            confidence = 0.0
            evidence = ("concealed slot sizes are unavailable",)
        else:
            # Keep a stable four-location schema even after a player has won
            # and therefore no longer contributes a concealed slot. Missing
            # locations receive zero weight instead of disappearing from the
            # posterior object.
            weights = {location: 0.0 for location in LOCATION_ORDER}
            weights["wall"] = max(0.0, float(public.wall_count.value or 0))
            for location, player in hidden_slots.items():
                void = player.void_suit.value if player.void_suit.status is not ObservationStatus.UNKNOWN else None
                suit_factor = 0.18 if void == tile.suit.value else 1.0
                weights[location] = max(0.0, float(player.concealed_count.value or 0)) * suit_factor
            total = sum(weights.values())
            probabilities = (
                {location: weight / total for location, weight in weights.items()}
                if total > 0.0
                else {location: 0.25 for location in LOCATION_ORDER}
            )
            status = ObservationStatus.ESTIMATED
            confidence = 0.55 if total > 0.0 else 0.0
            evidence = ("public count and dingque slot prior",)
        result.append(
            TileLocationBelief(
                tile_index=index,
                tile=tile_to_str(tile),
                visible_count=visible_count,
                unresolved_count=unresolved,
                probabilities=probabilities,
                status=status,
                confidence=confidence,
                evidence=evidence,
            )
        )
    return tuple(result)


def _visible_counts(public: PublicGameState) -> list[int]:
    counts = [0] * 27
    for player in public.players:
        if player.concealed_hand.status is ObservationStatus.OBSERVED and player.concealed_hand.value is not None:
            for tile_text in player.concealed_hand.value:
                counts[_tile_index(tile_text)] += 1
        if player.melds.value is not None:
            for meld in player.melds.value:
                for tile_text in meld.tiles:
                    counts[_tile_index(tile_text)] += 1
        if player.river.value is not None:
            for tile_text in player.river.value:
                counts[_tile_index(tile_text)] += 1
    own = next(player for player in public.players if player.relative_position == 0)
    for event in public.events:
        if event.kind in {"discard", "self_draw", "rob_kong"} and event.tile is not None:
            # Discards are already counted from rivers. Win tiles are included
            # only when they are not already represented by the perspective
            # player's observed concealed hand.
            if event.kind != "discard":
                if (
                    event.kind == "self_draw"
                    and event.player_id == public.perspective_player
                    and own.concealed_hand.value is not None
                    and event.tile in own.concealed_hand.value
                ):
                    continue
                counts[_tile_index(event.tile)] += 1
    return counts


def _hidden_slots(public: PublicGameState) -> dict[str, object]:
    by_relative: dict[str, object] = {}
    for player in public.players:
        # A won player's concealed hand remains unknown unless the public
        # adapter explicitly supplies a revealed hand. Their known hand size
        # still occupies tile slots and must participate in conservation.
        if player.relative_position == 0:
            continue
        relative = {1: "next", 2: "across", 3: "previous"}.get(player.relative_position)
        if relative is not None and player.concealed_count.status is not ObservationStatus.UNKNOWN:
            by_relative[relative] = player
    return by_relative


def _tile_index(tile_text: str) -> int:
    suit = tile_text[-1]
    rank = int(tile_text[:-1])
    return SUITS.index(next(item for item in SUITS if item.value == suit)) * 9 + rank - 1
