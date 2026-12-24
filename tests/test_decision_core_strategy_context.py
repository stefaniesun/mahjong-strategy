from __future__ import annotations

from decision_core.adapters.from_engine import from_engine
from decision_core.inference.hand_structure import infer_hand_structures
from decision_core.inference.hand_type_belief import infer_hand_type_beliefs
from decision_core.inference.opponent_evidence import analyze_opponent_discard_evidence
from decision_core.inference.suit_pressure import infer_suit_pressure
from decision_core.inference.tile_location import infer_tile_location_beliefs
from decision_core.inference.wait_belief import infer_wait_beliefs
from decision_core.strategy_context import derive_strategy_context
from engine.game import Game


def test_strategy_context_exposes_components_and_mode() -> None:
    game = Game(seed=71)
    state = game.reset()
    public = from_engine(state, perspective_player=0).public
    evidence = analyze_opponent_discard_evidence(public)
    pressure = infer_suit_pressure(public)
    structures = infer_hand_structures(public, pressure, evidence)
    waits = infer_wait_beliefs(public, structures, evidence, infer_tile_location_beliefs(public))
    types = infer_hand_type_beliefs(public, structures, waits, pressure)
    context = derive_strategy_context(public, opponent_waits=waits, hand_types=types, suit_pressure=pressure)

    assert context.recommended_mode in {"attack", "balanced", "defense"}
    assert 0.0 <= context.opponent_threat_score <= 1.0
    assert 0.0 <= context.mode_confidence <= 1.0
