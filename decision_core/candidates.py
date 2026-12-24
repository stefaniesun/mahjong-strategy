from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from decision_core.contract import DecisionContract, decision_contract_v1
from decision_core.types import ObservationStatus
from state.action_space import action_to_index


@dataclass(frozen=True, slots=True)
class HandShapeDelta:
    pre_shanten: int | None
    post_shanten: int | None
    useful_live_count: float | None
    keeps_ting: bool | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "pre_shanten": self.pre_shanten,
            "post_shanten": self.post_shanten,
            "useful_live_count": self.useful_live_count,
            "keeps_ting": self.keeps_ting,
        }


@dataclass(frozen=True, slots=True)
class DefenseEffect:
    safe_against_all: bool | None
    max_dealin_probability: float | None
    multi_ron_probability: float | None
    opponent_probabilities: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "safe_against_all": self.safe_against_all,
            "max_dealin_probability": self.max_dealin_probability,
            "multi_ron_probability": self.multi_ron_probability,
            "opponent_probabilities": list(self.opponent_probabilities),
        }


@dataclass(frozen=True, slots=True)
class ScoreEffect:
    expected_fan: float | None
    expected_score: float | None
    immediate_kong_income: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "expected_fan": self.expected_fan,
            "expected_score": self.expected_score,
            "immediate_kong_income": self.immediate_kong_income,
        }


@dataclass(frozen=True, slots=True)
class FutureEffect:
    wall_draw_probability: float | None
    active_player_change: int | None
    pattern_preservation: Mapping[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "wall_draw_probability": self.wall_draw_probability,
            "active_player_change": self.active_player_change,
            "pattern_preservation": dict(self.pattern_preservation),
        }


@dataclass(frozen=True, slots=True)
class ActionCandidate:
    action_id: int
    action: Mapping[str, Any]
    hand_shape: HandShapeDelta
    defense: DefenseEffect
    score: ScoreEffect
    future: FutureEffect
    legal: bool = True
    importance: float | None = None
    extensions: Mapping[str, Any] = field(default_factory=dict)

    @property
    def kind(self) -> str:
        return str(self.action.get("kind", ""))

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "action": dict(self.action),
            "legal": self.legal,
            "hand_shape": self.hand_shape.to_dict(),
            "defense": self.defense.to_dict(),
            "score": self.score.to_dict(),
            "future": self.future.to_dict(),
            "importance": self.importance,
            "extensions": dict(self.extensions),
        }


@dataclass(frozen=True, slots=True)
class CandidateTable:
    candidates: tuple[ActionCandidate, ...]
    action_space_size: int
    contract_version: str

    def by_action_id(self, action_id: int) -> ActionCandidate:
        for candidate in self.candidates:
            if candidate.action_id == action_id:
                return candidate
        raise KeyError(action_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_space_size": self.action_space_size,
            "contract_version": self.contract_version,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }


def build_candidate_table(
    actions: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...],
    *,
    contract: DecisionContract | None = None,
    hand_shape_by_action: Mapping[int, HandShapeDelta] | None = None,
    defense_by_action: Mapping[int, DefenseEffect] | None = None,
    score_by_action: Mapping[int, ScoreEffect] | None = None,
    future_by_action: Mapping[int, FutureEffect] | None = None,
    extensions_by_action: Mapping[int, Mapping[str, Any]] | None = None,
) -> CandidateTable:
    contract = contract or decision_contract_v1()
    hand_shape_by_action = hand_shape_by_action or {}
    defense_by_action = defense_by_action or {}
    score_by_action = score_by_action or {}
    future_by_action = future_by_action or {}
    extensions_by_action = extensions_by_action or {}
    candidates: list[ActionCandidate] = []
    for action in actions:
        clean = {key: value for key, value in action.items() if key not in {"conditionally_legal", "depends_on"}}
        action_id = action_to_index(clean)
        candidates.append(
            ActionCandidate(
                action_id=action_id,
                action=clean,
                hand_shape=hand_shape_by_action.get(action_id, HandShapeDelta(None, None, None, None)),
                defense=defense_by_action.get(action_id, DefenseEffect(None, None, None)),
                score=score_by_action.get(action_id, ScoreEffect(None, None)),
                future=future_by_action.get(action_id, FutureEffect(None, None)),
                extensions=dict(extensions_by_action.get(action_id, {})),
            )
        )
    return CandidateTable(
        candidates=tuple(sorted(candidates, key=lambda item: item.action_id)),
        action_space_size=contract.action_space_size,
        contract_version=contract.version,
    )
