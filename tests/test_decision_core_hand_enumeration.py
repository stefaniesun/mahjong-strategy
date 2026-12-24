from __future__ import annotations

from decision_core.adapters.from_engine import from_engine
from decision_core.inference.hand_enumeration import (
    enumerate_all_hidden_hand_candidates,
    enumerate_hidden_hand_candidates,
)
from decision_core.inference.hand_structure import infer_hand_structures
from decision_core.inference.opponent_evidence import analyze_opponent_discard_evidence
from decision_core.inference.suit_pressure import infer_suit_pressure
from decision_core.inference.tile_location import infer_tile_location_beliefs
from engine.game import Game


def test_hidden_hand_enumeration_is_bounded_and_uses_public_counts() -> None:
    game = Game(seed=107)
    state = game.reset()
    public = from_engine(state, perspective_player=0).public
    evidence = analyze_opponent_discard_evidence(public)
    pressure = infer_suit_pressure(public)
    structures = infer_hand_structures(public, pressure, evidence)
    locations = infer_tile_location_beliefs(public)

    candidates = enumerate_hidden_hand_candidates(
        public,
        structures[0],
        locations,
        evidence[0],
        max_candidates=5,
    )

    assert 0 < len(candidates) <= 5
    assert all(candidate.tile_total == structures[0].concealed_count for candidate in candidates)
    assert abs(sum(candidate.probability for candidate in candidates) - 1.0) < 1e-6
    assert all(all(0 <= count <= 4 for count in candidate.tile_counts) for candidate in candidates)


def test_all_hidden_hand_candidates_have_no_opponent_private_hand_reference() -> None:
    game = Game(seed=109)
    state = game.reset()
    public = from_engine(state, perspective_player=0).public
    evidence = analyze_opponent_discard_evidence(public)
    pressure = infer_suit_pressure(public)
    structures = infer_hand_structures(public, pressure, evidence)
    locations = infer_tile_location_beliefs(public)
    result = enumerate_all_hidden_hand_candidates(public, structures, locations, evidence)

    assert set(result) == {item.player_id for item in structures}
    for candidates in result.values():
        assert all(candidate.tile_total > 0 for candidate in candidates)
