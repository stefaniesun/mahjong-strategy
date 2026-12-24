from __future__ import annotations

from dataclasses import dataclass

from decision_core.candidates import CandidateTable
from decision_core.inference.hand_type_belief import HandTypeBelief
from decision_core.inference.own_hand import OwnHandStructure
from decision_core.inference.endgame import EndgameAnalysis
from decision_core.inference.suit_pressure import SuitPressureTable
from decision_core.inference.wait_belief import OpponentWaitBelief
from decision_core.types import PublicGameState


@dataclass(frozen=True, slots=True)
class StrategyContext:
    own_win_probability: float
    own_expected_fan: float
    own_attack_value: float
    opponent_threat_score: float
    deal_in_risk: float
    score_pressure: float
    endgame_pressure: float
    recommended_mode: str
    mode_confidence: float

    def to_dict(self) -> dict:
        return {
            "own_win_probability": self.own_win_probability,
            "own_expected_fan": self.own_expected_fan,
            "own_attack_value": self.own_attack_value,
            "opponent_threat_score": self.opponent_threat_score,
            "deal_in_risk": self.deal_in_risk,
            "score_pressure": self.score_pressure,
            "endgame_pressure": self.endgame_pressure,
            "recommended_mode": self.recommended_mode,
            "mode_confidence": self.mode_confidence,
        }


def derive_strategy_context(
    public: PublicGameState,
    *,
    candidates: CandidateTable | None = None,
    opponent_waits: tuple[OpponentWaitBelief, ...] = (),
    hand_types: tuple[HandTypeBelief, ...] = (),
    suit_pressure: SuitPressureTable | None = None,
    own_hand: OwnHandStructure | None = None,
    endgame: EndgameAnalysis | None = None,
) -> StrategyContext:
    own = next(player for player in public.players if player.relative_position == 0)
    own_count = int(own.concealed_count.value or 0)
    if own.won.value:
        own_win_probability = 0.96
    elif own_hand is not None:
        own_win_probability = max(
            0.02,
            min(
                0.9,
                0.24
                + max(0, 6 - own_hand.shanten) * 0.08
                + min(1.0, len(own_hand.ting_tiles) / 8.0) * 0.18
                + min(1.0, len(own_hand.useful_tiles) / 12.0) * 0.08,
            ),
        )
    else:
        own_win_probability = max(0.02, min(0.8, 0.10 + own_count / 70.0))
    own_expected_fan = 0.0
    if suit_pressure is not None:
        own_expected_fan = min(4.0, max(item.attack_value for item in suit_pressure.suits) * 2.0)
    own_attack = max(0.0, min(1.0, own_win_probability * (0.5 + own_expected_fan / 4.0)))
    opponent_threat = 0.0
    for wait in opponent_waits:
        type_belief = next((item for item in hand_types if item.player_id == wait.player_id), None)
        fan = type_belief.expected_fan if type_belief is not None else 0.0
        opponent_threat += wait.tenpai_probability * (1.0 + fan / 4.0)
    opponent_threat = max(0.0, min(1.0, opponent_threat / 3.0))
    deal_in_risk = 0.0
    if candidates is not None:
        deal_in_risk = max(
            (candidate.defense.multi_ron_probability or 0.0) for candidate in candidates.candidates
        ) if candidates.candidates else 0.0
    if endgame is not None:
        deal_in_risk = max(deal_in_risk, endgame.multi_ron_risk, endgame.max_wait_tile_risk * 0.75)
    score = int(own.score.value or 0)
    score_pressure = max(0.0, min(1.0, abs(score) / 20.0))
    wall_count = int(public.wall_count.value or 0)
    endgame_pressure = max(0.0, min(1.0, 1.0 - wall_count / 108.0))
    if endgame is not None:
        endgame_pressure = max(endgame_pressure, endgame.last_tile_pressure)
    attack_score = own_attack + max(0.0, score / 40.0)
    defense_score = opponent_threat * 0.7 + deal_in_risk * 0.7 + endgame_pressure * 0.2
    if attack_score - defense_score > 0.18:
        mode = "attack"
    elif defense_score - attack_score > 0.18:
        mode = "defense"
    else:
        mode = "balanced"
    confidence = min(0.95, 0.35 + abs(attack_score - defense_score))
    return StrategyContext(
        own_win_probability=own_win_probability,
        own_expected_fan=own_expected_fan,
        own_attack_value=own_attack,
        opponent_threat_score=opponent_threat,
        deal_in_risk=deal_in_risk,
        score_pressure=score_pressure,
        endgame_pressure=endgame_pressure,
        recommended_mode=mode,
        mode_confidence=confidence,
    )
