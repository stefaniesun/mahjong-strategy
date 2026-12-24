from __future__ import annotations

from decision_core.adapters.from_engine import from_engine
from decision_core.candidate_features import build_discard_candidate_table
from decision_core.decision_importance import assess_decision_importance
from decision_core.inference.opponent_evidence import analyze_opponent_discard_evidence
from decision_core.inference.suit_pressure import infer_suit_pressure
from decision_core.inference.tile_location import infer_tile_location_beliefs
from decision_core.inference.hand_structure import infer_hand_structures
from decision_core.inference.hand_type_belief import infer_hand_type_beliefs
from decision_core.inference.wait_belief import infer_wait_beliefs
from decision_core.strategy_context import derive_strategy_context
from engine.game import Game
from engine.tiles import tile_to_str


def test_forced_action_is_not_marked_critical() -> None:
    game = Game(seed=73)
    state = game.reset()
    action = {"kind": "discard", "tile": tile_to_str(state.hands[0].tiles()[0])}
    public = from_engine(state, perspective_player=0, legal_actions=[action]).public
    table = build_discard_candidate_table(public)
    context = derive_strategy_context(public)
    importance = assess_decision_importance(public, table, context)

    assert importance.critical is False
    assert importance.inference_budget == "fast"


def test_multiple_discard_actions_get_importance_metadata() -> None:
    game = Game(seed=79)
    state = game.reset()
    actions = [{"kind": "discard", "tile": tile_to_str(tile)} for tile in state.hands[0].tiles()]
    public = from_engine(state, perspective_player=0, legal_actions=actions).public
    evidence = analyze_opponent_discard_evidence(public)
    pressure = infer_suit_pressure(public)
    structures = infer_hand_structures(public, pressure, evidence)
    waits = infer_wait_beliefs(public, structures, evidence, infer_tile_location_beliefs(public))
    types = infer_hand_type_beliefs(public, structures, waits, pressure)
    table = build_discard_candidate_table(public, tile_locations=infer_tile_location_beliefs(public), opponent_waits=waits)
    context = derive_strategy_context(public, candidates=table, opponent_waits=waits, hand_types=types, suit_pressure=pressure)
    importance = assess_decision_importance(public, table, context)

    assert importance.score >= 0.0
    assert importance.reasons
