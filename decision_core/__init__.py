"""Versioned, structured decision data shared by all strategy paths."""

from decision_core.contract import (
    DecisionContract,
    FeatureRegistry,
    FeatureSpec,
    decision_contract_v1,
)
from decision_core.build import build_decision_snapshot, build_from_game
from decision_core.projections import (
    DEFAULT_CANDIDATE_FIELDS,
    TensorLayout,
    TensorProjection,
    project_structured,
    project_tensor,
)
from decision_core.inference.trace import InferenceTrace
from decision_core.big_hand_assist import BigHandDecision, BigHandRoute, simulate_big_hand_assist

__all__ = [
    "DecisionContract",
    "FeatureRegistry",
    "FeatureSpec",
    "decision_contract_v1",
    "build_decision_snapshot",
    "build_from_game",
    "TensorLayout",
    "TensorProjection",
    "DEFAULT_CANDIDATE_FIELDS",
    "project_structured",
    "project_tensor",
    "InferenceTrace",
    "BigHandDecision",
    "BigHandRoute",
    "simulate_big_hand_assist",
]
