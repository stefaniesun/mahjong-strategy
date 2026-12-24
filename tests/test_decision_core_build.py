from __future__ import annotations

from decision_core import build_from_game
from engine.game import Game


def test_build_from_game_returns_one_complete_snapshot() -> None:
    game = Game(seed=83)
    game.reset()
    snapshot = build_from_game(game, 0)

    assert snapshot.contract.version == "decision.v1"
    assert "suit_pressure" in snapshot.derived
    assert "tile_location" in snapshot.beliefs
    assert "opponent_wait" in snapshot.beliefs
    assert "opponent_hand_type" in snapshot.beliefs
    assert "table" in snapshot.candidates
    assert snapshot.metadata["inference_budget"] in {"fast", "standard", "deep"}
    payload = snapshot.to_dict()
    assert payload["contract_version"] == "decision.v1"
    assert payload["public"]["legal_actions"]["status"] == "observed"
