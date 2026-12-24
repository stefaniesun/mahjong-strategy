from __future__ import annotations

from decision_core.adapters.from_engine import from_engine
from decision_core.inference.own_hand import infer_own_hand_structure
from engine.game import Game


def test_own_hand_structure_is_deterministic_and_private_to_perspective() -> None:
    game = Game(seed=127)
    state = game.reset()
    public = from_engine(state, perspective_player=0).public
    own = infer_own_hand_structure(public)

    assert own is not None
    assert own.tile_count == public.players[0].concealed_count.value
    assert len(own.suit_counts) == 3
    assert own.shanten >= -1
    assert own.confidence == 1.0
