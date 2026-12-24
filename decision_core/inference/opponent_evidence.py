from __future__ import annotations

from dataclasses import dataclass

from decision_core.types import ObservationStatus, PublicEvent, PublicGameState, PublicPlayerState
from engine.tiles import SUITS


@dataclass(frozen=True, slots=True)
class OpponentDiscardEvidence:
    player_id: int
    relative_position: int
    discard_count: int
    suit_counts: tuple[int, int, int]
    suit_release_rates: tuple[float, float, float]
    suit_retention_rates: tuple[float, float, float]
    early_suit_retention: tuple[float, float, float]
    late_release_suit: int | None
    repeated_tile_count: int
    evidence: tuple[str, ...]
    confidence: float
    tedashi_count: int = 0
    tsumogiri_count: int = 0
    mode_observation_count: int = 0
    wait_change_signal: float = 0.0
    tile_discard_counts: tuple[int, ...] = (0,) * 27

    def to_dict(self) -> dict:
        return {
            "player_id": self.player_id,
            "relative_position": self.relative_position,
            "discard_count": self.discard_count,
            "suit_counts": list(self.suit_counts),
            "suit_release_rates": list(self.suit_release_rates),
            "suit_retention_rates": list(self.suit_retention_rates),
            "early_suit_retention": list(self.early_suit_retention),
            "late_release_suit": self.late_release_suit,
            "repeated_tile_count": self.repeated_tile_count,
            "evidence": list(self.evidence),
            "confidence": self.confidence,
            "tedashi_count": self.tedashi_count,
            "tsumogiri_count": self.tsumogiri_count,
            "mode_observation_count": self.mode_observation_count,
            "wait_change_signal": self.wait_change_signal,
            "tile_discard_counts": list(self.tile_discard_counts),
        }


def analyze_opponent_discard_evidence(public: PublicGameState) -> tuple[OpponentDiscardEvidence, ...]:
    result: list[OpponentDiscardEvidence] = []
    for player in public.players:
        if player.relative_position == 0:
            continue
        result.append(
            _analyze_player(
                player,
                tuple(event for event in public.events if event.player_id == player.player_id),
            )
        )
    return tuple(result)


def _analyze_player(player: PublicPlayerState, events: tuple[PublicEvent, ...] = ()) -> OpponentDiscardEvidence:
    river = tuple(player.river.value or ()) if player.river.value is not None else ()
    # Claimed discards disappear from the river but remain evidence of a release.
    history = tuple(e.tile for e in events if e.kind == "discard" and e.tile and e.sequence is not None)
    if len(history) >= len(river):
        river = history
    suit_counts = tuple(sum(tile[-1] == suit.value for tile in river) for suit in SUITS)
    total = len(river)
    rates = tuple(count / total if total else 0.0 for count in suit_counts)
    retention = tuple(1.0 - rate if total else 0.5 for rate in rates)
    early = river[: min(6, len(river))]
    early_counts = tuple(sum(tile[-1] == suit.value for tile in early) for suit in SUITS)
    early_total = len(early)
    early_retention = tuple(1.0 - count / early_total if early_total else 0.5 for count in early_counts)
    late = river[max(0, len(river) - 4) :]
    late_counts = tuple(sum(tile[-1] == suit.value for tile in late) for suit in SUITS)
    late_release_suit = None if not late else max(range(3), key=lambda index: late_counts[index])
    repeated = len(river) - len(set(river))
    tile_discard_counts = [0] * 27
    for tile_text in river:
        tile_discard_counts[_tile_index(tile_text)] += 1
    mode_events = [event for event in events if event.kind == "discard" and event.mode is not None]
    tedashi_count = sum(_discard_mode(event.mode) == "tedashi" for event in mode_events)
    tsumogiri_count = sum(_discard_mode(event.mode) == "tsumogiri" for event in mode_events)
    mode_observation_count = tedashi_count + tsumogiri_count
    evidence: list[str] = []
    if total >= 4:
        for index, suit in enumerate(SUITS):
            if suit_counts[index] == 0:
                evidence.append(f"retains_{suit.value}_through_opening")
    if repeated:
        evidence.append("repeated_tile_release")
    if late_release_suit is not None and late_counts[late_release_suit] >= 2:
        evidence.append(f"late_release_{SUITS[late_release_suit].value}")
    if tsumogiri_count:
        evidence.append("tsumogiri_observed")
    if tedashi_count:
        evidence.append("tedashi_observed")
    wait_change_signal = min(
        0.9,
        repeated * 0.12
            + max(0, total - 7) * 0.025
        + (0.08 if tedashi_count >= 2 and tsumogiri_count >= 1 else 0.0),
    )
    if wait_change_signal >= 0.2:
        evidence.append("possible_wait_change")
    return OpponentDiscardEvidence(
        player_id=player.player_id,
        relative_position=player.relative_position,
        discard_count=total,
        suit_counts=suit_counts,
        suit_release_rates=rates,
        suit_retention_rates=retention,
        early_suit_retention=early_retention,
        late_release_suit=late_release_suit,
        repeated_tile_count=repeated,
        evidence=tuple(evidence),
        confidence=1.0 if player.river.status is ObservationStatus.OBSERVED else player.river.confidence,
        tedashi_count=tedashi_count,
        tsumogiri_count=tsumogiri_count,
        mode_observation_count=mode_observation_count,
        wait_change_signal=wait_change_signal,
        tile_discard_counts=tuple(tile_discard_counts),
    )


def _discard_mode(mode: str | None) -> str | None:
    if mode is None:
        return None
    normalized = str(mode).lower()
    if normalized in {"tedashi", "hand", "manual", "discard_from_hand"}:
        return "tedashi"
    if normalized in {"tsumogiri", "draw", "drawn", "discard_drawn"}:
        return "tsumogiri"
    return None


def _tile_index(tile_text: str) -> int:
    suit = tile_text[-1]
    rank = int(tile_text[:-1])
    return SUITS.index(next(item for item in SUITS if item.value == suit)) * 9 + rank - 1
