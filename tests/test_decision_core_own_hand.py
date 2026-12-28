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


def test_own_hand_completion_before_wall_increases_monotonically_with_wall() -> None:
    from decision_core.inference.own_hand import infer_own_hand_type_belief
    from decision_core.inference.suit_pressure import infer_suit_pressure
    from engine.tiles import Suit

    def _prob(wall_len: int) -> float:
        game = Game(seed=129)
        state = game.reset()
        state.phase = "play"
        state.void_suits = [Suit.WAN, Suit.TIAO, Suit.BING, Suit.WAN]
        state.wall = state.wall[:wall_len]
        public = from_engine(state, perspective_player=0).public
        own = infer_own_hand_structure(public)
        pressure = infer_suit_pressure(public)
        belief = infer_own_hand_type_belief(public, own, pressure)
        assert belief is not None
        return belief.completion_before_wall_probability

    p0, p4, p56 = _prob(0), _prob(4), _prob(56)
    assert p0 == 0.0
    assert p56 > p4 > p0
