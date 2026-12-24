from __future__ import annotations

from dataclasses import dataclass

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
            river = tuple(player.river.value or ()) if player.river.value is not None else ()
            total = len(river)
            releases = sum(tile[-1] == suit_code for tile in river)
            release_rate = releases / total if total else 0.0
            release_rates.append(release_rate)
            retention.append(1.0 - release_rate if total else 0.5)
            void = player.void_suit.value if player.void_suit.status is not ObservationStatus.UNKNOWN else None
            pressure = 0.5
            if player.relative_position != 0 and not bool(player.won.value):
                if void == suit_code:
                    pressure *= 0.25
                else:
                    pressure *= 1.0 - 0.65 * release_rate
                    if total >= 4 and releases == 0:
                        pressure = min(1.0, pressure + 0.25)
            player_pressure.append(max(0.0, min(1.0, pressure)))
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
