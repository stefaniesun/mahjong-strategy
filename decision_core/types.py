from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, Mapping, TypeVar

from decision_core.contract import DecisionContract


T = TypeVar("T")


class ObservationStatus(str, Enum):
    OBSERVED = "observed"
    ESTIMATED = "estimated"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ObservationValue(Generic[T]):
    value: T | None
    status: ObservationStatus
    confidence: float
    source: str = "observed"

    def __post_init__(self) -> None:
        status = self.status if isinstance(self.status, ObservationStatus) else ObservationStatus(self.status)
        object.__setattr__(self, "status", status)
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("observation confidence must be in [0, 1]")
        if status is ObservationStatus.OBSERVED and self.confidence != 1.0:
            raise ValueError("observed values must have confidence 1.0")
        if status is ObservationStatus.UNKNOWN and (self.value is not None or self.confidence != 0.0):
            raise ValueError("unknown values must have no value and zero confidence")
        if not self.source:
            raise ValueError("observation source must be non-empty")

    @classmethod
    def observed(cls, value: T, *, source: str = "observed") -> "ObservationValue[T]":
        return cls(value=value, status=ObservationStatus.OBSERVED, confidence=1.0, source=source)

    @classmethod
    def estimated(cls, value: T, confidence: float, *, source: str = "estimated") -> "ObservationValue[T]":
        return cls(value=value, status=ObservationStatus.ESTIMATED, confidence=confidence, source=source)

    @classmethod
    def unknown(cls, *, source: str = "unknown") -> "ObservationValue[Any]":
        return cls(value=None, status=ObservationStatus.UNKNOWN, confidence=0.0, source=source)

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": _to_jsonable(self.value),
            "status": self.status.value,
            "confidence": self.confidence,
            "source": self.source,
        }


@dataclass(frozen=True, slots=True)
class PublicMeld:
    kind: str
    tiles: tuple[str, ...]
    exposed: bool
    from_player: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "tiles": list(self.tiles),
            "exposed": self.exposed,
            "from_player": self.from_player,
        }


@dataclass(frozen=True, slots=True)
class PublicPlayerState:
    player_id: int
    relative_position: int
    concealed_hand: ObservationValue[tuple[str, ...]]
    concealed_count: ObservationValue[int]
    melds: ObservationValue[tuple[PublicMeld, ...]]
    river: ObservationValue[tuple[str, ...]]
    void_suit: ObservationValue[str | None]
    won: ObservationValue[bool]
    score: ObservationValue[int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "player_id": self.player_id,
            "relative_position": self.relative_position,
            "concealed_hand": self.concealed_hand.to_dict(),
            "concealed_count": self.concealed_count.to_dict(),
            "melds": self.melds.to_dict(),
            "river": self.river.to_dict(),
            "void_suit": self.void_suit.to_dict(),
            "won": self.won.to_dict(),
            "score": self.score.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class PublicEvent:
    kind: str
    player_id: int
    tile: str | None = None
    sequence: int | None = None
    mode: str | None = None
    from_player: int | None = None
    kong_kind: str | None = None
    kong_income: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "player_id": self.player_id,
            "tile": self.tile,
            "sequence": self.sequence,
            "mode": self.mode,
            "from_player": self.from_player,
            "kong_kind": self.kong_kind,
            "kong_income": self.kong_income,
        }


@dataclass(frozen=True, slots=True)
class PublicGameState:
    perspective_player: int
    phase: ObservationValue[str]
    current_player: ObservationValue[int]
    dealer: ObservationValue[int]
    wall_count: ObservationValue[int]
    players: tuple[PublicPlayerState, ...]
    events: tuple[PublicEvent, ...]
    swap_choices: tuple[ObservationValue[tuple[str, ...]], ...]
    pending_discard: ObservationValue[dict[str, Any]]
    pending_rob_kong: ObservationValue[dict[str, Any]]
    legal_actions: ObservationValue[tuple[dict[str, Any], ...]]
    win_order: ObservationValue[tuple[int, ...]]
    rule_config: ObservationValue[dict[str, Any]]
    swap_direction: ObservationValue[int] = field(default_factory=ObservationValue.unknown)
    own_turn: ObservationValue[dict[str, Any]] = field(default_factory=ObservationValue.unknown)

    def to_dict(self) -> dict[str, Any]:
        return {
            "perspective_player": self.perspective_player,
            "phase": self.phase.to_dict(),
            "current_player": self.current_player.to_dict(),
            "dealer": self.dealer.to_dict(),
            "wall_count": self.wall_count.to_dict(),
            "players": [player.to_dict() for player in self.players],
            "events": [event.to_dict() for event in self.events],
            "swap_choices": [choice.to_dict() for choice in self.swap_choices],
            "pending_discard": self.pending_discard.to_dict(),
            "pending_rob_kong": self.pending_rob_kong.to_dict(),
            "legal_actions": self.legal_actions.to_dict(),
            "win_order": self.win_order.to_dict(),
            "rule_config": self.rule_config.to_dict(),
            "swap_direction": self.swap_direction.to_dict(),
            "own_turn": self.own_turn.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class DecisionSnapshot:
    contract: DecisionContract
    public: PublicGameState
    derived: Mapping[str, Any] = field(default_factory=dict)
    beliefs: Mapping[str, Any] = field(default_factory=dict)
    candidates: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract.version,
            "contract_digest": self.contract.schema_digest,
            "public": self.public.to_dict(),
            "derived": _to_jsonable(dict(self.derived)),
            "beliefs": _to_jsonable(dict(self.beliefs)),
            "candidates": _to_jsonable(dict(self.candidates)),
            "metadata": _to_jsonable(dict(self.metadata)),
        }


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, ObservationValue):
        return value.to_dict()
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return value.to_dict()
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    return value
