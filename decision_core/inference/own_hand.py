from __future__ import annotations

from dataclasses import dataclass
from math import exp

from decision_core.types import ObservationStatus, PublicGameState, PublicPlayerState
from decision_core.inference.suit_pressure import SuitPressureTable
from engine.hand import Hand
from engine.meld import Meld, MeldKind
from engine.tiles import SUITS, Suit, Tile, parse_tile, tile_to_str
from engine.ting_check import ting_tiles
from state.hand_analysis import shanten, useful_tiles


@dataclass(frozen=True, slots=True)
class OwnHandStructure:
    """Deterministic private-hand facts available to the acting player."""

    tile_count: int
    shanten: int
    useful_tiles: tuple[str, ...]
    ting_tiles: tuple[str, ...]
    suit_counts: tuple[int, int, int]
    void_suit: str | None
    void_tile_count: int
    pair_count: int
    triplet_count: int
    quad_count: int
    singleton_tiles: tuple[str, ...]
    confidence: float

    def to_dict(self) -> dict:
        return {
            "tile_count": self.tile_count,
            "shanten": self.shanten,
            "useful_tiles": list(self.useful_tiles),
            "ting_tiles": list(self.ting_tiles),
            "suit_counts": list(self.suit_counts),
            "void_suit": self.void_suit,
            "void_tile_count": self.void_tile_count,
            "pair_count": self.pair_count,
            "triplet_count": self.triplet_count,
            "quad_count": self.quad_count,
            "singleton_tiles": list(self.singleton_tiles),
            "confidence": self.confidence,
        }


@dataclass(frozen=True, slots=True)
class OwnHandTypeBelief:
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
            "pure_suit": list(self.pure_suit),
            "seven_pairs": self.seven_pairs,
            "all_triplets": self.all_triplets,
            "ordinary_fast_win": self.ordinary_fast_win,
            "expected_fan": self.expected_fan,
            "completion_probability": self.completion_probability,
            "completion_before_wall_probability": self.completion_before_wall_probability,
            "confidence": self.confidence,
        }


def observed_hand(own: PublicPlayerState) -> Hand:
    hand = Hand.from_strings(own.concealed_hand.value or ())
    for meld in own.melds.value or ():
        hand.add_meld(Meld(MeldKind(meld.kind), tuple(map(parse_tile, meld.tiles)), meld.exposed, meld.from_player))
    return hand


def analyze_shape(hand: Hand, void: Suit | None) -> tuple[int, list[str]]:
    """Account for the tiles that still have to be discarded before winning.

    The generic shanten calculation drops the void suit entirely. With four
    complete melds plus one void tile this incorrectly suggests a ready hand.
    """
    raw = shanten(hand, void)
    count = sum(t.suit is void for t in hand.tiles())
    can_discard = hand.size % 3 == 2
    distance = max(raw, count - int(can_discard))
    if not can_discard and distance == 0:
        waits = [tile_to_str(t) for t in sorted(ting_tiles(hand, void))]
        return (0, waits) if waits else (1, [])
    if raw == distance or can_discard:
        return distance, useful_tiles(hand, void)
    useful = []
    for index in range(27):
        tile = Tile.from_index(index)
        if tile.suit is void or hand.count(tile) == 4:
            continue
        trial = Hand(counts=list(hand.counts), melds=list(hand.melds))
        trial.add(tile)
        if max(shanten(trial, void), count - 1) < distance:
            useful.append(tile_to_str(tile))
    return distance, useful


def infer_own_hand_structure(public: PublicGameState) -> OwnHandStructure | None:
    own = next(player for player in public.players if player.relative_position == 0)
    if own.concealed_hand.status is ObservationStatus.UNKNOWN or own.concealed_hand.value is None:
        return None
    hand = observed_hand(own)
    void_suit = None
    if own.void_suit.status is not ObservationStatus.UNKNOWN and own.void_suit.value is not None:
        void_suit = next((suit for suit in SUITS if suit.value == own.void_suit.value), None)
    counts = tuple(sum(tile.suit is suit for tile in hand.tiles()) for suit in SUITS)
    distance, improvements = analyze_shape(hand, void_suit)
    useful = tuple(sorted(improvements))
    waits = tuple(improvements) if distance == 0 and hand.size % 3 == 1 else ()
    singleton_tiles = tuple(
        tile_to_str(tile)
        for tile in hand.tiles()
        if hand.count(tile) == 1
    )
    void_count = sum(tile.suit is void_suit for tile in hand.tiles())
    return OwnHandStructure(
        tile_count=hand.size,
        shanten=distance,
        useful_tiles=useful,
        ting_tiles=waits,
        suit_counts=counts,
        void_suit=None if void_suit is None else void_suit.value,
        void_tile_count=void_count,
        pair_count=sum(1 for count in hand.counts if count >= 2),
        triplet_count=sum(1 for count in hand.counts if count >= 3),
        quad_count=sum(1 for count in hand.counts if count >= 4),
        singleton_tiles=singleton_tiles,
        confidence=1.0,
    )


def infer_own_hand_type_belief(
    public: PublicGameState,
    structure: OwnHandStructure | None,
    pressure: SuitPressureTable,
) -> OwnHandTypeBelief | None:
    if structure is None or structure.tile_count <= 0:
        return None
    total = max(1, structure.tile_count)
    own = next(player for player in public.players if player.relative_position == 0)
    melds = own.melds.value or ()
    fixed_suits = {tile[-1] for meld in melds for tile in meld.tiles}
    # ``suit_counts`` describes concealed tiles because that is the hand
    # shape input. Route valuation also needs the already exposed tiles. A
    # pure-suit route keeps every exposed tile, so omitting a pong or kong
    # systematically understates its probability and supply advantage.
    route_suit_counts = list(structure.suit_counts)
    route_tile_total = total
    for meld in melds:
        route_tile_total += len(meld.tiles)
        for tile in meld.tiles:
            route_suit_counts["WTB".index(tile[-1])] += 1
    route_total = max(1, route_tile_total)
    pure_suit = tuple(
        0.0
        if suit.value == structure.void_suit or fixed_suits - {suit.value}
        else max(
            0.0,
            min(
                0.98,
                (route_suit_counts[index] / route_total) ** 1.35
                * (0.45 + 0.55 * pressure.get(suit.value).attack_value)
                * min(1.0, route_suit_counts[index] / 8.0),
            ),
        )
        for index, suit in enumerate(SUITS)
    )
    seven_pairs = 0.0 if melds else max(0.0, min(0.95, structure.pair_count / 7.0 * 0.72))
    all_triplets = max(0.0, min(0.95, (structure.triplet_count + len(melds)) / 4.0 * 0.78))
    ordinary = max(
        0.0,
        min(
            0.98,
            0.55
            + max(0, 5 - structure.shanten) * 0.08
            + min(1.0, len(structure.useful_tiles) / 12.0) * 0.12,
        ),
    )
    wall = max(0, int(public.wall_count.value or 0))
    completion = max(
        0.02,
        min(0.98, 0.72 - max(0, structure.shanten) * 0.12 + min(1.0, len(structure.ting_tiles) / 8.0) * 0.18),
    )
    wall_rem_factor = 0.0 if wall == 0 else min(0.98, 1.0 - exp(-wall / 24.0))
    completion_before_wall = max(0.0, min(0.98, completion * wall_rem_factor))
    expected_fan = min(
        4.0,
        max(pure_suit, default=0.0) * 4.0
        + seven_pairs * 2.0
        + all_triplets * 2.0
        + ordinary * 0.8,
    )
    return OwnHandTypeBelief(
        pure_suit=pure_suit,
        seven_pairs=seven_pairs,
        all_triplets=all_triplets,
        ordinary_fast_win=ordinary,
        expected_fan=expected_fan,
        completion_probability=completion,
        completion_before_wall_probability=completion_before_wall,
        confidence=structure.confidence,
    )
