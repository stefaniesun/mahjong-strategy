from __future__ import annotations

from dataclasses import dataclass
from math import exp

from decision_core.types import ObservationStatus, PublicGameState, PublicPlayerState
from engine.tiles import SUITS, Tile


@dataclass(frozen=True, slots=True)
class SuitPressure:
    suit: str
    own_count: int
    visible_count: int
    remaining_count: int
    active_void_count: int
    active_non_void_count: int
    release_rate: float
    retention_rate: float
    flush_pressure_by_player: tuple[float, float, float, float]
    attack_value: float
    defense_value: float
    confidence: float

    def to_dict(self) -> dict:
        return {
            "suit": self.suit,
            "own_count": self.own_count,
            "visible_count": self.visible_count,
            "remaining_count": self.remaining_count,
            "active_void_count": self.active_void_count,
            "active_non_void_count": self.active_non_void_count,
            "release_rate": self.release_rate,
            "retention_rate": self.retention_rate,
            "flush_pressure_by_player": list(self.flush_pressure_by_player),
            "attack_value": self.attack_value,
            "defense_value": self.defense_value,
            "confidence": self.confidence,
        }


@dataclass(frozen=True, slots=True)
class SuitPressureTable:
    suits: tuple[SuitPressure, SuitPressure, SuitPressure]

    def get(self, suit: str) -> SuitPressure:
        for item in self.suits:
            if item.suit == suit:
                return item
        raise KeyError(suit)

    def to_dict(self) -> dict[str, dict]:
        return {item.suit: item.to_dict() for item in self.suits}


def infer_suit_pressure(public: PublicGameState) -> SuitPressureTable:
    own = next(player for player in public.players if player.relative_position == 0)
    active = [player for player in public.players if not bool(player.won.value)]
    pressures: list[SuitPressure] = []
    discards_by_player = {
        player.player_id: _player_discards(public, player)
        for player in public.players
    }
    meld_suits_by_player = {
        player.player_id: tuple(
            meld.tiles[0][-1]
            for meld in (player.melds.value or ())
            if meld.tiles
        )
        for player in public.players
    }
    for suit in SUITS:
        suit_code = suit.value
        own_count = _player_suit_count(own, suit_code)
        visible_count = _visible_suit_count(public, suit_code)
        remaining_count = max(0, 36 - visible_count)
        active_void_count = sum(
            player.void_suit.value == suit_code
            for player in active
            if player.void_suit.status is not ObservationStatus.UNKNOWN
        )
        active_non_void_count = len(active) - active_void_count
        release_rates: list[float] = []
        retention: list[float] = []
        player_pressure: list[float] = []
        for player in public.players:
            discards = discards_by_player[player.player_id]
            total = len(discards)
            releases = sum(tile[-1] == suit_code for tile in discards)
            release_rate = releases / total if total else 0.0
            release_rates.append(release_rate)
            retention.append(1.0 - release_rate if total else 0.5)
            void = player.void_suit.value if player.void_suit.status is not ObservationStatus.UNKNOWN else None
            pressure = _compute_player_flush_pressure(
                player=player,
                suit_code=suit_code,
                void_suit=void,
                discards=discards,
                meld_suits=meld_suits_by_player[player.player_id],
            )
            player_pressure.append(pressure)
        release_rate = (sum(release_rates) - release_rates[own.player_id]) / 3.0
        retention_rate = (sum(retention) - retention[own.player_id]) / 3.0
        attack_value = max(0.0, min(1.0, (own_count / 14.0) * (remaining_count / 36.0)))
        defense_value = max(
            0.0,
            min(1.0, (active_void_count / 3.0) * 0.6 + release_rate * 0.4),
        )
        pressures.append(
            SuitPressure(
                suit=suit_code,
                own_count=own_count,
                visible_count=visible_count,
                remaining_count=remaining_count,
                active_void_count=active_void_count,
                active_non_void_count=active_non_void_count,
                release_rate=release_rate,
                retention_rate=retention_rate,
                flush_pressure_by_player=tuple(player_pressure),
                attack_value=attack_value,
                defense_value=defense_value,
                confidence=1.0,
            )
        )
    return SuitPressureTable(tuple(pressures))


def _player_discards(public: PublicGameState, player: PublicPlayerState) -> tuple[str, ...]:
    """Return full chronological discards for a player, recovering claimed tiles from events."""
    river = tuple(player.river.value or ()) if player.river.value is not None else ()
    history = tuple(
        event.tile
        for event in public.events
        if event.kind == "discard"
        and event.player_id == player.player_id
        and event.tile
        and event.sequence is not None
    )
    return history if len(history) >= len(river) else river


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + exp(-max(-20.0, min(20.0, x))))


def _compute_player_flush_pressure(
    *,
    player: PublicPlayerState,
    suit_code: str,
    void_suit: str | None,
    discards: tuple[str, ...],
    meld_suits: tuple[str, ...],
) -> float:
    """Estimate single-suit flush concentration from non-void discards and exposed melds.

    Uses only leak-free public facts:
    1. Void-suit discards are excluded from the flush denominator so clearing a void suit
       never triggers false pure-suit pressure, while dumping the other non-void suit
       immediately after clearing void (including deceptive dingque) is detected sharply.
    2. Exposed melds in another suit rule out pure suit (capped low while keeping non-void
       ordering above the void suit for downstream suit_distribution).
    3. Exposed melds concentrated in `suit_code` add strong evidence for `suit_code`.
    """
    if player.relative_position == 0 or bool(player.won.value):
        return 0.5
    if void_suit == suit_code:
        return 0.05

    nv_s = sum(1 for tile in discards if tile[-1] == suit_code)
    nv_other = sum(
        1
        for tile in discards
        if tile[-1] != suit_code and (void_suit is None or tile[-1] != void_suit)
    )
    m_s = sum(1 for ms in meld_suits if ms == suit_code)
    m_other = sum(1 for ms in meld_suits if ms != suit_code)

    if m_other > 0:
        # Pure suit in `suit_code` is structurally impossible once another suit is melded.
        # Keep a small non-zero value above void_suit (0.05) so downstream suit_distribution
        # still distinguishes active non-void suits from the void suit.
        return max(0.06, min(0.18, 0.12 + 0.025 * min(2, m_s) - 0.015 * min(4, nv_s)))

    # When void_suit is unknown, discards outside `suit_code` mix two suits (one likely void).
    eff_other = float(nv_other) if void_suit is not None else 0.5 * float(nv_other)
    other_weight = 0.72 if nv_s == 0 else 0.42
    logit = (
        -1.15
        + other_weight * min(5.5, eff_other)
        - 0.85 * min(5.0, float(nv_s))
        + 0.95 * min(3.5, float(m_s))
    )
    return max(0.0, min(1.0, _sigmoid(logit)))


def _player_suit_count(player: PublicPlayerState, suit: str) -> int:
    if player.concealed_hand.status is ObservationStatus.UNKNOWN or player.concealed_hand.value is None:
        return 0
    return sum(tile[-1] == suit for tile in player.concealed_hand.value)


def _visible_suit_count(public: PublicGameState, suit: str) -> int:
    total = 0
    for player in public.players:
        if player.concealed_hand.status is ObservationStatus.OBSERVED and player.concealed_hand.value is not None:
            total += sum(tile[-1] == suit for tile in player.concealed_hand.value)
        if player.river.value is not None:
            total += sum(tile[-1] == suit for tile in player.river.value)
        if player.melds.value is not None:
            total += sum(tile[-1] == suit for meld in player.melds.value for tile in meld.tiles)
    return total
