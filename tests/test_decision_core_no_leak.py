from __future__ import annotations

from copy import deepcopy

from decision_core.adapters.from_engine import from_engine
from engine.game import Game
from engine.state import PendingRobKong
from engine.tiles import parse_tile


def test_hidden_wall_and_opponent_hands_do_not_change_public_snapshot() -> None:
    game = Game(seed=31)
    state = game.reset()
    altered = deepcopy(state)
    altered.wall.reverse()
    altered.hands[1].counts = list(reversed(altered.hands[1].counts))

    left = from_engine(state, perspective_player=0).public.to_dict()
    right = from_engine(altered, perspective_player=0).public.to_dict()

    assert left == right


def test_rob_kong_eligible_players_are_not_exposed_as_public_hidden_state() -> None:
    game = Game(seed=37)
    state = game.reset()
    state.pending_rob_kong = PendingRobKong(
        kong_player=1,
        tile=parse_tile("5W"),
        winners=[0, 2],
        immediate=False,
    )
    first = from_engine(state, perspective_player=0).public.to_dict()
    state.pending_rob_kong.winners[:] = [3]
    second = from_engine(state, perspective_player=0).public.to_dict()

    assert first == second
    assert "winners" not in str(first["pending_rob_kong"])
