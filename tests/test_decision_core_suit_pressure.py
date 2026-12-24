from __future__ import annotations

from decision_core.adapters.from_engine import from_engine
from decision_core.inference.suit_pressure import infer_suit_pressure
from engine.game import Game
from engine.tiles import Suit, parse_tile


def test_suit_pressure_exposes_dingque_concentration() -> None:
    game = Game(seed=47)
    state = game.reset()
    state.void_suits = [Suit.WAN, Suit.WAN, Suit.WAN, Suit.TIAO]
    public = from_engine(state, perspective_player=0).public
    table = infer_suit_pressure(public)

    wan = table.get("W")
    bing = table.get("B")
    assert wan.active_void_count == 3
    assert wan.active_non_void_count == 1
    assert wan.defense_value > bing.defense_value
    assert len(wan.flush_pressure_by_player) == 4


def test_pressure_follows_the_player_when_the_viewpoint_rotates():
    from decision_core import build_from_game

    game = Game(seed=82)
    state = game.reset()
    state.rivers[0] = [parse_tile("2W"), parse_tile("4W")]
    state.rivers[1] = [parse_tile("3T"), parse_tile("6T"), parse_tile("8B"), parse_tile("5B")]
    snapshot = build_from_game(game, 2)
    pressure = snapshot.derived["suit_pressure"].get("W")
    assert pressure.release_rate == 1 / 3
    beliefs = {item.player_id: item for item in snapshot.beliefs["opponent_hand_type"]}
    assert beliefs[1].pure_suit[0] > beliefs[0].pure_suit[0]
