from __future__ import annotations

from dataclasses import dataclass

from decision_core.candidates import CandidateTable
from decision_core.strategy_context import StrategyContext
from decision_core.types import PublicGameState


@dataclass(frozen=True, slots=True)
class DecisionImportance:
    score: float
    critical: bool
    reasons: tuple[str, ...]
    action_value_spread: float
    inference_budget: str

    def to_dict(self) -> dict:
        return {
            "score": self.score,
            "critical": self.critical,
            "reasons": list(self.reasons),
            "action_value_spread": self.action_value_spread,
            "inference_budget": self.inference_budget,
        }


def assess_decision_importance(
    public: PublicGameState,
    candidates: CandidateTable,
    strategy: StrategyContext,
) -> DecisionImportance:
    if len(candidates.candidates) <= 1:
        return DecisionImportance(0.0, False, ("forced_action",), 0.0, _budget(public))
    shanten_values = [
        candidate.hand_shape.post_shanten
        for candidate in candidates.candidates
        if candidate.hand_shape.post_shanten is not None
    ]
    risk_values = [
        candidate.defense.multi_ron_probability
        for candidate in candidates.candidates
        if candidate.defense.multi_ron_probability is not None
    ]
    spread = 0.0
    reasons: list[str] = []
    if shanten_values and max(shanten_values) != min(shanten_values):
        spread += 0.35
        reasons.append("changes_shanten")
    if risk_values and max(risk_values) - min(risk_values) >= 0.08:
        spread += min(0.35, max(risk_values) - min(risk_values))
        reasons.append("risk_reward_gap")
    if strategy.recommended_mode != "balanced":
        spread += 0.15
        reasons.append("strategy_mode_pressure")
    if strategy.endgame_pressure >= 0.55:
        spread += 0.15
        reasons.append("endgame_pressure")
    if not reasons:
        reasons.append("multiple_legal_actions")
    score = max(0.0, min(1.0, spread))
    return DecisionImportance(
        score=score,
        critical=score >= 0.35,
        reasons=tuple(reasons),
        action_value_spread=score,
        inference_budget=_budget(public, critical=score >= 0.35),
    )


def _budget(public: PublicGameState, *, critical: bool = False) -> str:
    wall_count = int(public.wall_count.value or 0)
    if critical and wall_count <= 36:
        return "deep"
    if critical or wall_count <= 54:
        return "standard"
    return "fast"
