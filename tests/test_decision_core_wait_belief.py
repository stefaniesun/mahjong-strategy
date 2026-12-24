from __future__ import annotations

from decision_core.adapters.from_engine import from_engine
from decision_core.inference.hand_structure import infer_hand_structures
from decision_core.inference.opponent_evidence import analyze_opponent_discard_evidence
from decision_core.inference.suit_pressure import infer_suit_pressure
from decision_core.inference.tile_location import infer_tile_location_beliefs
from decision_core.inference.wait_belief import infer_wait_beliefs
from engine.game import Game


def test_wait_belief_is_per_player_and_probabilities_are_bounded() -> None:
    game = Game(seed=59)
    state = game.reset()
    public = from_engine(state, perspective_player=0).public
    evidence = analyze_opponent_discard_evidence(public)
    pressure = infer_suit_pressure(public)
    structures = infer_hand_structures(public, pressure, evidence)
    waits = infer_wait_beliefs(public, structures, evidence, infer_tile_location_beliefs(public))

    assert len(waits) == 3
    assert all(0.0 <= item.tenpai_probability <= 1.0 for item in waits)
    assert all(len(item.tile_probabilities) == 27 for item in waits)
    assert all(0.0 <= value <= 1.0 for item in waits for value in item.tile_probabilities)
