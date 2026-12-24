from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from decision_core.types import ObservationStatus, PublicGameState
from engine.tiles import SUITS, Tile, tile_to_str


LOCATION_ORDER = ("wall", "next", "across", "previous")
RELATIVE_TO_SLOT = {1: "next", 2: "across", 3: "previous"}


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


def compute_swap_floors_by_slot(public: PublicGameState) -> dict[str, tuple[int, ...]]:
    """Deterministic lower bound on tiles known to remain in the swap recipient's hand.

    Uses only the perspective player's own swapped-out tiles and public events/melds/rivers
    of the recipient seat (zero hidden-state leakage).
    """
    if public.phase.value != "play":
        return {}
    direction = public.swap_direction.value
    if direction is None:
        return {}
    actor = public.perspective_player
    if actor >= len(public.swap_choices):
        return {}
    own_swap = public.swap_choices[actor]
    if own_swap.status is ObservationStatus.UNKNOWN or not own_swap.value:
        return {}
    recipient_id = (actor - int(direction)) % 4
    if recipient_id == actor:
        return {}
    recipient = next((p for p in public.players if p.player_id == recipient_id), None)
    if recipient is None:
        return {}
    slot = RELATIVE_TO_SLOT.get(recipient.relative_position)
    if slot is None:
        return {}

    floor = [0] * 27
    for tile_text in own_swap.value:
        floor[_tile_index(tile_text)] += 1

    # Subtract tiles publicly released by the recipient (events include claimed discards)
    river = tuple(recipient.river.value or ())
    event_discards = tuple(
        e.tile for e in public.events
        if e.kind == "discard" and e.player_id == recipient_id and e.tile and e.sequence is not None
    )
    discards = event_discards if len(event_discards) >= len(river) else river
    for tile_text in discards:
        floor[_tile_index(tile_text)] -= 1

    for meld in recipient.melds.value or ():
        if not meld.tiles:
            continue
        idx = _tile_index(meld.tiles[0])
        if meld.kind == "pong":
            from_hand = 2
        elif not meld.exposed:
            from_hand = 4
        else:
            from_hand = 3
        floor[idx] -= from_hand

    for event in public.events:
        if event.kind == "rob_kong" and event.from_player == recipient_id and event.tile:
            floor[_tile_index(event.tile)] -= 1

    floor = [max(0, c) for c in floor]
    concealed = recipient.concealed_count.value
    if not any(floor) or (concealed is not None and sum(floor) > int(concealed)):
        return {}
    return {slot: tuple(floor)}


def infer_tile_location_beliefs(public: PublicGameState) -> tuple[TileLocationBelief, ...]:
    """Infer unresolved tile locations from public counts, dingque slots, and swap floors."""

    visible = _visible_counts(public)
    hidden_slots = _hidden_slots(public)
    swap_floors = compute_swap_floors_by_slot(public)
    # Clamp swap floors to unresolved counts so inconsistent inputs never violate conservation.
    clamped_floors: dict[str, list[int]] = {}
    for slot, vec in swap_floors.items():
        if slot in hidden_slots:
            clamped_floors[slot] = [min(vec[i], max(0, 4 - min(4, visible[i]))) for i in range(27)]
    floor_totals = {slot: sum(vec) for slot, vec in clamped_floors.items()}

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
            fixed_for_tile = {
                slot: clamped_floors[slot][index]
                for slot in clamped_floors
                if clamped_floors[slot][index] > 0
            }
            fixed_sum = min(unresolved, sum(fixed_for_tile.values()))
            free_unresolved = max(0, unresolved - fixed_sum)

            weights = {location: 0.0 for location in LOCATION_ORDER}
            weights["wall"] = max(0.0, float(public.wall_count.value or 0))
            for location, player in hidden_slots.items():
                void = player.void_suit.value if player.void_suit.status is not ObservationStatus.UNKNOWN else None
                suit_factor = 0.18 if void == tile.suit.value else 1.0
                free_cap = max(0.0, float(player.concealed_count.value or 0) - float(floor_totals.get(location, 0)))
                weights[location] = free_cap * suit_factor
            total = sum(weights.values())
            free_probs = (
                {location: weight / total for location, weight in weights.items()}
                if total > 0.0
                else {location: 0.25 for location in LOCATION_ORDER}
            )
            if fixed_sum > 0:
                probabilities = {
                    location: (fixed_for_tile.get(location, 0) + free_unresolved * free_probs[location]) / unresolved
                    for location in LOCATION_ORDER
                }
                status = ObservationStatus.OBSERVED if free_unresolved == 0 else ObservationStatus.ESTIMATED
                confidence = 1.0 if free_unresolved == 0 else min(0.95, 0.55 + 0.4 * (fixed_sum / unresolved))
                evidence = ("public count and dingque slot prior", "known swap holding floor")
            else:
                probabilities = free_probs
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
        if player.relative_position == 0:
            continue
        relative = RELATIVE_TO_SLOT.get(player.relative_position)
        if relative is not None and player.concealed_count.status is not ObservationStatus.UNKNOWN:
            by_relative[relative] = player
    return by_relative


def _tile_index(tile_text: str) -> int:
    suit = tile_text[-1]
    rank = int(tile_text[:-1])
    return SUITS.index(next(item for item in SUITS if item.value == suit)) * 9 + rank - 1
