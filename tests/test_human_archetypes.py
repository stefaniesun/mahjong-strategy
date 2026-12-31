"""Unit tests for the Human-Archetype Opponent Library & close-margin stochastic sampling."""
from __future__ import annotations

import random

import numpy as np
import pytest

from assistant.recorder import PublicRecorder
from engine.actions import Action, ActionKind
from engine.config import RuleConfig
from engine.game import Game
from engine.hand import Hand
from engine.state import GameState, PendingDiscard
from engine.tiles import Suit, Tile, parse_tile
from play.ai import DEFAULT_V7_PPO, load_ai
from play.session import next_actor
from policies.human_archetypes import (
    HumanArchetypeLeaguePool,
    HumanArchetypePolicy,
    _compute_persona_logit_bias,
    sample_close_action,
)
from policies.tile_seq_policy import engine_action_to_index


def test_close_margin_sampling_mixes_close_moves_and_blocks_blunders():
    legal = [
        Action(kind=ActionKind.DISCARD, tile=parse_tile("1W")),
        Action(kind=ActionKind.DISCARD, tile=parse_tile("2W")),
        Action(kind=ActionKind.DISCARD, tile=parse_tile("9B")),
    ]
    logits = np.full((637,), -100.0, dtype=np.float32)
    logits[engine_action_to_index(legal[0])] = 2.0   # top-1
    logits[engine_action_to_index(legal[1])] = 1.6   # very close alternative (gap = 0.4)
    logits[engine_action_to_index(legal[2])] = -3.0  # clear blunder (gap = 5.0)

    rng = random.Random(42)
    picks = {0: 0, 1: 0, 2: 0}
    flips = 0
    for _ in range(300):
        act, flipped = sample_close_action(
            legal,
            logits,
            temperature=0.9,
            close_logit_margin=1.6,
            min_alt_prob=0.10,
            rng=rng,
        )
        if flipped:
            flips += 1
        picks[legal.index(act)] += 1

    assert picks[2] == 0, "must never pick blunder outside close_logit_margin"
    assert picks[0] > 100 and picks[1] > 60, f"expected healthy mix among close actions, got {picks}"
    assert flips == picks[1]


def test_persona_logit_biases_match_human_archetype_intents():
    # 1. `human_flush` on a 3-void-1 Wan table with only 5 Wan tiles still pushes Wan flush!
    h_flush = Hand.from_strings(["1W", "3W", "5W", "7W", "9W", "2T", "3T", "4T", "6T", "7T", "8T", "2T", "5T", "9T"])
    st_flush = GameState(
        hands=[h_flush, Hand(), Hand(), Hand()],
        wall=[Tile.from_index(0)] * 40,
        phase="play",
        void_suits=[Suit.BING, Suit.WAN, Suit.WAN, Suit.WAN],  # 3 opponents void Wan!
    )
    leg_flush = [
        Action(kind=ActionKind.DISCARD, tile=parse_tile("1W")),
        Action(kind=ActionKind.DISCARD, tile=parse_tile("5T")),
    ]
    b_flush = _compute_persona_logit_bias("human_flush", st_flush, 0, leg_flush)
    assert b_flush[engine_action_to_index(leg_flush[1])] > 4.0   # shed Tiao
    assert b_flush[engine_action_to_index(leg_flush[0])] < -2.0  # keep Wan

    # 2. `human_qidu` with 5 pairs concealed refuses to pong & sheds singletons
    h_qidu = Hand.from_strings(["1W", "1W", "3W", "3W", "5W", "5W", "2T", "2T", "7T", "7T", "4W", "8T", "9T"])
    st_qidu = GameState(
        hands=[h_qidu, Hand(), Hand(), Hand()],
        wall=[Tile.from_index(0)] * 35,
        phase="play",
        void_suits=[Suit.BING, Suit.WAN, Suit.TIAO, Suit.BING],
        pending_discard=PendingDiscard(discarder=1, tile=parse_tile("1W")),
    )
    leg_pong = [
        Action(kind=ActionKind.PONG, tile=parse_tile("1W")),
        Action(kind=ActionKind.PASS),
    ]
    b_qidu_pong = _compute_persona_logit_bias("human_qidu", st_qidu, 0, leg_pong)
    assert b_qidu_pong[engine_action_to_index(leg_pong[0])] < -6.0

    # 3. `human_greed` biases PASS on an early 0-fan discard win
    h_greed = Hand.from_strings(["1W", "2W", "3W", "4W", "5W", "6W", "2T", "3T", "4T", "7T", "8T", "5W", "5W"])
    st_greed = GameState(
        hands=[h_greed, Hand(), Hand(), Hand()],
        wall=[Tile.from_index(0)] * 36,
        phase="play",
        void_suits=[Suit.BING, Suit.BING, Suit.WAN, Suit.TIAO],
        pending_discard=PendingDiscard(discarder=3, tile=parse_tile("9T")),
        rule_config=RuleConfig(max_fan=3, self_draw_mode="add_di"),
    )
    leg_win = [Action(kind=ActionKind.WIN), Action(kind=ActionKind.PASS)]
    b_greed = _compute_persona_logit_bias("human_greed", st_greed, 0, leg_win)
    assert b_greed[engine_action_to_index(leg_win[1])] >= 6.0


@pytest.mark.skipif(not DEFAULT_V7_PPO.is_file(), reason="Gen3 champion checkpoint not present")
def test_human_league_pool_shared_weights_and_full_game():
    pool, tag = load_ai("human_league")
    assert isinstance(pool, HumanArchetypeLeaguePool)
    assert "拟人麻将馆" in tag

    # Verify all personas share the exact same underlying TileSeqNet instance (zero extra RAM)
    models = {id(inst.base_policy.model) for inst in pool._instances.values()}
    assert len(models) == 1

    # Verify 3 distinct seat labels per hand and round-trip force_seat_labels
    pool.assign_hand_seats(random.Random(12), seed=12)
    summary = pool.seat_summary()
    assert len(summary) == 3 and len(set(summary.values())) == 3

    pool.force_seat_labels({1: "清一色狂魔", 2: "七对门清党", 3: "贪牌赌徒"})
    assert pool.seat_label(1) == "清一色狂魔"
    assert pool.seat_label(2) == "七对门清党"
    assert pool.seat_label(3) == "贪牌赌徒"

    # Play one full legal zero-sum game with all 4 seats using the league
    game = Game(seed=77, dealer=0)
    game.reset()
    rec = PublicRecorder(game)
    steps = 0
    while not game.state.finished and steps < 500:
        actor = next_actor(game)
        if actor is None:
            break
        legal = game.legal_actions(actor)
        act = pool.choose_from_game(game.state, rec, actor, legal)
        assert act in legal
        rec.step(actor, act)
        steps += 1
    assert game.state.finished
    assert sum(game.state.scores) == 0
