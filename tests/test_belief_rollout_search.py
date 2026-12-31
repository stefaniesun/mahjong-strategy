"""Unit & zero-leakage tests for System 2 Belief-Guided Rollout Search."""
from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import pytest

from assistant.recorder import PublicRecorder
from engine.actions import ActionKind
from engine.config import RuleConfig
from engine.game import Game
from engine.hand import Hand
from engine.tiles import SUITS, Tile
from play.ai import DEFAULT_V7_PPO
from play.session import next_actor
from policies.belief_rollout_search import (
    BeliefRolloutPolicy,
    SearchConfig,
    sample_determinized_worlds,
)
from policies.shanten import shanten


def _advance_to_play_turn(seed: int, min_play_steps: int = 12) -> tuple[Game, PublicRecorder, int]:
    rng = random.Random(seed)
    game = Game(seed=seed, dealer=seed % 4, config=RuleConfig(max_fan=3, self_draw_mode="add_di"))
    game.reset()
    rec = PublicRecorder(game)
    play_steps = 0
    while not game.state.finished:
        actor = next_actor(game)
        if actor is None:
            break
        legal = game.legal_actions(actor)
        if game.state.phase == "play":
            if play_steps >= min_play_steps and len(legal) >= 3 and game.state.pending_discard is None:
                return game, rec, actor
            play_steps += 1
        rec.step(actor, rng.choice(legal))
    raise RuntimeError("Could not reach target play turn")


def test_determinization_conservation_and_tenpai_rate():
    game, rec, viewer = _advance_to_play_turn(seed=42, min_play_steps=16)
    st = game.state

    # High tenpai probability + concentrated dealin on 5W (index 4)
    beliefs = {
        "tile_loc_prob": np.full((27, 4), 0.25, dtype=np.float32),
        "opp_tenpai_prob": np.array([0.95, 0.95, 0.95], dtype=np.float32),
        "opp_pure_prob": np.zeros((3, 3), dtype=np.float32),
        "dealin_prob": np.full((27,), 0.02, dtype=np.float32),
    }
    beliefs["dealin_prob"][4] = 0.85

    worlds = sample_determinized_worlds(st, rec, viewer, beliefs, num_worlds=20, rng=random.Random(7))
    assert len(worlds) == 20

    tenpai_hits = 0
    tenpai_eligible = 0
    for opp_counts, wall_indices in worlds:
        assert len(wall_indices) == len(st.wall)
        # Verify exact 4-copy conservation for all 27 tiles
        tot = list(st.hands[viewer].counts)
        for p in range(4):
            if p != viewer:
                assert sum(opp_counts[p]) == st.hands[p].size
                for t in range(27):
                    tot[t] += opp_counts[p][t]
            for m in st.hands[p].melds:
                for mt in m.tiles:
                    tot[mt.index] += 1
            for rt in st.rivers[p]:
                tot[rt.index] += 1
            wr = st.win_records[p]
            if wr is not None and wr.tile is not None and p != viewer:
                tot[wr.tile.index] += 1
        for ti in wall_indices:
            tot[ti] += 1
        assert all(c == 4 for c in tot), f"Tile conservation violated: {tot}"

        # Verify structured tenpai hands are actually shanten == 0
        for p in range(4):
            if p == viewer or st.won[p]:
                continue
            if st.hands[p].size % 3 == 1:
                tenpai_eligible += 1
                h = Hand(counts=list(opp_counts[p]), melds=list(st.hands[p].melds))
                if shanten(h, st.void_suits[p]) == 0:
                    tenpai_hits += 1

    assert tenpai_eligible > 0
    assert tenpai_hits / tenpai_eligible >= 0.70, (
        f"Structured tenpai rate too low: {tenpai_hits}/{tenpai_eligible}"
    )


@pytest.mark.skipif(not DEFAULT_V7_PPO.is_file(), reason="Gen3 champion checkpoint not present")
def test_searcher_zero_information_leakage():
    """Prove searcher output is bit-identical even when hidden hands, wall, scores & opp locks change."""
    game1, rec1, viewer = _advance_to_play_turn(seed=77, min_play_steps=18)
    legal = game1.legal_actions(viewer)

    # Create a twin game with IDENTICAL public state & viewer hand, but completely scrambled hidden state
    game2 = copy.deepcopy(game1)
    rec2 = copy.deepcopy(rec1)
    st2 = game2.state

    # Pool all hidden tiles (opponents + wall) and redistribute differently
    hidden_pool: list[Tile] = list(st2.wall)
    opp_sizes = {}
    for p in range(4):
        if p != viewer:
            opp_sizes[p] = st2.hands[p].size
            hidden_pool.extend(st2.hands[p].tiles())
            st2.hands[p].counts = [0] * 27
    random.Random(999).shuffle(hidden_pool)
    idx = 0
    for p in range(4):
        if p != viewer:
            for _ in range(opp_sizes[p]):
                st2.hands[p].add(hidden_pool[idx])
                idx += 1
    st2.wall = hidden_pool[idx:]
    # Mutate hidden scores & hidden opponent pass locks
    st2.scores = [32, -16, -8, -8]
    for p in range(4):
        if p != viewer:
            st2.passed_hu_lock[p] = True
            st2.passed_fan[p] = 3

    cfg = SearchConfig(
        num_worlds=12,
        trigger_top1_prob=1.01,
        max_uncertain_wall=100,
        min_cand_prob=0.0,
        rollout_mode="neural",
        max_plies=4,
        seed=123,
    )
    pol1 = BeliefRolloutPolicy(DEFAULT_V7_PPO, device="cpu", config=cfg)
    pol2 = BeliefRolloutPolicy(DEFAULT_V7_PPO, device="cpu", config=cfg)

    act1, diag1 = pol1.choose_with_diagnostics(game1.state, rec1, viewer, legal)
    act2, diag2 = pol2.choose_with_diagnostics(game2.state, rec2, viewer, legal)

    assert diag1["searched"] is True
    assert act1 == act2
    assert diag1 == diag2


@pytest.mark.skipif(not DEFAULT_V7_PPO.is_file(), reason="Gen3 champion checkpoint not present")
@pytest.mark.parametrize("mode", ["full", "hybrid", "neural"])
def test_belief_rollout_full_game_both_modes(mode: str):
    cfg = SearchConfig(num_worlds=8, rollout_mode=mode, max_plies=4, max_uncertain_wall=60, seed=5)
    pol = BeliefRolloutPolicy(DEFAULT_V7_PPO, device="cpu", config=cfg)
    game = Game(seed=105, dealer=1, config=RuleConfig(max_fan=3, self_draw_mode="add_di"))
    game.reset()
    rec = PublicRecorder(game)
    steps = 0
    while not game.state.finished and steps < 500:
        actor = next_actor(game)
        if actor is None:
            break
        legal = game.legal_actions(actor)
        act = pol.choose_from_game(game.state, rec, actor, legal)
        assert act in legal
        rec.step(actor, act)
        steps += 1
    assert game.state.finished
    assert sum(game.state.scores) == 0
    assert pol.stats_searched > 0
