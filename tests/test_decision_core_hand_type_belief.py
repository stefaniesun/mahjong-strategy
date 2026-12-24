from __future__ import annotations

from decision_core.adapters.from_engine import from_engine
from decision_core.inference.hand_structure import infer_hand_structures
from decision_core.inference.hand_type_belief import infer_hand_type_beliefs
from decision_core.inference.opponent_evidence import analyze_opponent_discard_evidence
from decision_core.inference.suit_pressure import infer_suit_pressure
from decision_core.inference.tile_location import infer_tile_location_beliefs
from decision_core.inference.wait_belief import infer_wait_beliefs
from engine.game import Game


def test_hand_type_belief_keeps_big_hand_types_separate() -> None:
    game = Game(seed=61)
    state = game.reset()
    public = from_engine(state, perspective_player=0).public
    evidence = analyze_opponent_discard_evidence(public)
    pressure = infer_suit_pressure(public)
    structures = infer_hand_structures(public, pressure, evidence)
    waits = infer_wait_beliefs(public, structures, evidence, infer_tile_location_beliefs(public))
    types = infer_hand_type_beliefs(public, structures, waits, pressure)

    assert len(types) == 3
    assert all(len(item.pure_suit) == 3 for item in types)
    assert all(0.0 <= item.seven_pairs <= 1.0 for item in types)
    assert all(0.0 <= item.completion_before_wall_probability <= 1.0 for item in types)
