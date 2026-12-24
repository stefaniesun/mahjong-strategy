from __future__ import annotations

from decision_core.adapters.from_engine import from_engine
from decision_core.candidate_features import build_discard_candidate_table
from decision_core.inference.opponent_evidence import analyze_opponent_discard_evidence
from decision_core.inference.suit_pressure import infer_suit_pressure
from decision_core.inference.tile_location import infer_tile_location_beliefs
from decision_core.inference.hand_structure import infer_hand_structures
from decision_core.inference.wait_belief import infer_wait_beliefs
from engine.game import Game
from engine.tiles import tile_to_str


def test_discard_candidates_align_to_legal_action_ids() -> None:
    game = Game(seed=67)
    state = game.reset()
    actions = [
        {"kind": "discard", "tile": tile_to_str(tile)}
        for tile in state.hands[0].tiles()
    ]
    public = from_engine(state, perspective_player=0, legal_actions=actions).public
    evidence = analyze_opponent_discard_evidence(public)
    pressure = infer_suit_pressure(public)
    structures = infer_hand_structures(public, pressure, evidence)
    waits = infer_wait_beliefs(public, structures, evidence, infer_tile_location_beliefs(public))
    table = build_discard_candidate_table(
        public,
        tile_locations=infer_tile_location_beliefs(public),
        opponent_waits=waits,
    )

    assert table.action_space_size == 637
    assert len(table.candidates) == len(actions)
    assert all(candidate.action_id >= 0 for candidate in table.candidates)
    assert all(candidate.hand_shape.post_shanten is not None for candidate in table.candidates)
    assert all(candidate.defense.max_dealin_probability is not None for candidate in table.candidates)
