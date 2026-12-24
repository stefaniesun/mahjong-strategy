from __future__ import annotations

from dataclasses import replace

from decision_core.adapters.from_engine import from_engine
from decision_core.inference.endgame import analyze_endgame
from decision_core.inference.hand_structure import infer_hand_structures
from decision_core.inference.opponent_evidence import analyze_opponent_discard_evidence
from decision_core.inference.suit_pressure import infer_suit_pressure
from decision_core.inference.tile_location import infer_tile_location_beliefs
from decision_core.inference.wait_belief import infer_wait_beliefs
from decision_core.types import ObservationValue
from engine.game import Game


def test_endgame_analysis_exposes_tile_risk_and_deep_trigger() -> None:
    game = Game(seed=113)
    state = game.reset()
    public = from_engine(state, perspective_player=0).public
    public = replace(public, wall_count=ObservationValue.observed(20))
    evidence = analyze_opponent_discard_evidence(public)
    pressure = infer_suit_pressure(public)
    structures = infer_hand_structures(public, pressure, evidence)
    locations = infer_tile_location_beliefs(public)
    waits = infer_wait_beliefs(public, structures, evidence, locations)

    result = analyze_endgame(
        public,
        waits=waits,
        tile_locations=locations,
        chain_depth=2,
        confidence=0.7,
    )

    assert len(result.risk_by_tile) == 27
    assert all(0.0 <= value <= 1.0 for value in result.risk_by_tile)
    assert result.wall_count == 20
    assert result.chain_depth == 2
    assert result.confidence == 0.7
