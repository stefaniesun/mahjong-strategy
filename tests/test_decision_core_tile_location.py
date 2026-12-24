from __future__ import annotations

from decision_core.adapters.from_engine import from_engine
from decision_core.inference.tile_location import infer_tile_location_beliefs
from engine.game import Game
from engine.tiles import Suit


def test_tile_location_prior_conserves_four_copies() -> None:
    game = Game(seed=41)
    state = game.reset()
    public = from_engine(state, perspective_player=0).public
    beliefs = infer_tile_location_beliefs(public)

    assert len(beliefs) == 27
    assert all(0 <= item.visible_count <= 4 for item in beliefs)
    assert all(0 <= item.unresolved_count <= 4 for item in beliefs)
    assert all(abs(sum(item.probabilities.values()) - 1.0) < 1e-6 for item in beliefs if item.unresolved_count)


def test_dingque_changes_tile_location_prior() -> None:
    game = Game(seed=43)
    state = game.reset()
    state.void_suits = [Suit.WAN, Suit.WAN, Suit.TIAO, Suit.BING]
    public = from_engine(state, perspective_player=0).public
    beliefs = {item.tile: item for item in infer_tile_location_beliefs(public)}

    assert beliefs["1W"].probabilities["next"] < beliefs["1B"].probabilities["next"]
