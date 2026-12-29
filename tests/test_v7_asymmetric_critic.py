"""Unit & integration tests for Phase 2 Step 2.2: Asymmetric Privileged Critic in v7 PPO."""
from __future__ import annotations

import random
import numpy as np
import torch
import torch.nn.functional as F

from assistant.recorder import PublicRecorder
from engine.game import Game
from engine.hand import Hand
from engine.meld import Meld, MeldKind
from engine.tiles import Suit, parse_tile
from engine.ting_check import ting_tiles
from learning.models.privileged_critic import (
    V7_PRIV_DIM,
    PrivilegedCritic,
    PrivilegedCriticConfig,
    encode_v7_privileged_from_game,
)
from learning.models.tile_seq_net import (
    V7_ACTION_SIZE,
    V7_GLOBAL_DIM,
    V7_NUM_TILES,
    V7_PAD_TILE,
    V7_SEQ_LEN,
    V7_SEQ_META_DIM,
    V7_TILE_DIM,
    TileSeqNet,
    TileSeqNetConfig,
)
from play.session import next_actor
from policies.tile_seq_policy import encode_v7_from_game, engine_action_to_index
from tools.train_v7_ppo import _collect_paired_rollout_games, _collect_rollout_games


def test_privileged_critic_blocks_gradient_leakage_to_actor() -> None:
    actor_cfg = TileSeqNetConfig(
        d_model=64, d_seq=32, conv_blocks=1, transformer_layers=1, seq_layers=1, num_heads=4, seq_heads=2
    )
    actor = TileSeqNet(actor_cfg)
    critic = PrivilegedCritic(PrivilegedCriticConfig(actor_feat_dim=128, priv_dim=V7_PRIV_DIM, hidden_dim=64))

    tile_obs = torch.randn(4, V7_NUM_TILES, V7_TILE_DIM)
    global_obs = torch.randn(4, V7_GLOBAL_DIM)
    seq_tiles = torch.full((4, V7_SEQ_LEN), V7_PAD_TILE, dtype=torch.long)
    seq_meta = torch.zeros(4, V7_SEQ_LEN, V7_SEQ_META_DIM)
    legal_mask = torch.ones(4, V7_ACTION_SIZE, dtype=torch.bool)
    priv_obs = torch.randn(4, V7_PRIV_DIM)
    targets = torch.randn(4)

    out, feat_g = actor.forward_with_features(tile_obs, global_obs, seq_tiles, seq_meta, legal_mask=legal_mask)
    assert out.policy_logits.shape == (4, V7_ACTION_SIZE)
    assert feat_g.shape == (4, 128)

    v_priv = critic(feat_g, priv_obs)
    assert v_priv.shape == (4,)
    loss = F.smooth_l1_loss(v_priv, targets)
    loss.backward()

    # Privileged Critic parameters receive gradients
    assert critic.value_head.weight.grad is not None
    assert critic.priv_proj[0].weight.grad is not None
    # Public Actor parameters receive ZERO privileged gradients
    assert all(p.grad is None for p in actor.parameters())


def test_encode_v7_privileged_from_game_exact_layout() -> None:
    game = Game(seed=311)
    st = game.reset()
    st.phase = "play"
    st.void_suits = [Suit.WAN, Suit.TIAO, Suit.WAN, Suit.BING]
    # Seat 1 (next, rel 0): pure BING tenpai
    st.hands[1] = Hand.from_strings("2B 3B 4B 5B 6B 7B 8B 9B 5B 5B".split())
    st.hands[1].add_meld(Meld(MeldKind.PONG, (parse_tile("9B"),) * 3, exposed=True, from_player=0))
    # Seat 2 (across, rel 1): mixed non-tenpai
    st.hands[2] = Hand.from_strings("1T 4T 7T 9T 2B 5B 8B 9B 1B 3B 6B 2T 8T".split())
    # Seat 3 (prev, rel 2): won -> inactive for waits/meta, still encoded in concealed hands
    st.won[3] = True
    st.hands[3] = Hand.from_strings("1W 1W 2W 3W 4W 5W 6W 7W 8W 9W".split())

    vec = encode_v7_privileged_from_game(st, viewer=0)
    assert vec.shape == (V7_PRIV_DIM,)

    # Check concealed hands [0..81]
    for rel, opp in enumerate((1, 2, 3)):
        for ti in range(27):
            assert abs(vec[rel * 27 + ti] - st.hands[opp].counts[ti] * 0.25) < 1e-6

    # Check wall counts [81..108]
    for ti in range(27):
        wall_c = sum(1 for wt in st.wall if wt.index == ti)
        assert abs(vec[81 + ti] - wall_c * 0.25) < 1e-6

    # Check deal-in threat [108..135] & meta [135..144]
    waits1 = {t.index for t in ting_tiles(st.hands[1], st.void_suits[1])}
    for ti in range(27):
        assert vec[108 + ti] == (1.0 if ti in waits1 else 0.0)
    assert vec[135] == 1.0  # Seat 1 is tenpai
    assert vec[136] == 1.0  # Seat 1 is pure BING
    assert abs(vec[137] - min(1.0, len(waits1) / 9.0)) < 1e-6
    assert vec[138] == 0.0 and vec[139] == 0.0  # Seat 2 not tenpai, not pure
    assert vec[141] == 0.0 and vec[142] == 0.0  # Seat 3 won -> masked


class _PyPrivVecEnv:
    """Pure-Python mock matching RustVecEnv.encode_active_v7_privileged() for local CI tests."""

    def __init__(self, num_envs: int):
        self.games = [Game(seed=1) for _ in range(num_envs)]
        self.recs = []
        for g in self.games:
            g.reset()
            self.recs.append(PublicRecorder(g))

    def reset_one(self, e: int, seed: int, dealer: int):
        g = Game(seed=seed, dealer=dealer)
        g.reset()
        self.games[e] = g
        self.recs[e] = PublicRecorder(g)

    def finished_flags(self):
        return [g.state.finished for g in self.games]

    def scores_all(self):
        return [list(g.state.scores) for g in self.games]

    def encode_active_v7_privileged(self):
        env_ids, actors = [], []
        tiles, globs, seq_t, seq_m, masks, privs = [], [], [], [], [], []
        for i, (g, rec) in enumerate(zip(self.games, self.recs)):
            actor = next_actor(g)
            if actor is None:
                continue
            legal = g.legal_actions(actor)
            t_o, g_o, st_o, sm_o, m_o = encode_v7_from_game(g.state, rec, actor, legal)
            p_o = encode_v7_privileged_from_game(g.state, actor)
            env_ids.append(i)
            actors.append(actor)
            tiles.append(t_o.reshape(-1))
            globs.append(g_o)
            seq_t.append(st_o.astype(np.uint8))
            seq_m.append(sm_o.reshape(-1))
            masks.append(m_o)
            privs.append(p_o)
        if not env_ids:
            return [], [], [], [], [], [], [], []
        return (
            env_ids,
            actors,
            np.concatenate(tiles),
            np.concatenate(globs),
            np.concatenate(seq_t),
            np.concatenate(seq_m),
            np.concatenate(masks),
            np.concatenate(privs),
        )

    def step_active(self, env_ids, action_indices):
        for e, act_idx in zip(env_ids, action_indices):
            g = self.games[e]
            actor = next_actor(g)
            legal = g.legal_actions(actor)
            by_idx = {engine_action_to_index(a): a for a in legal}
            self.recs[e].step(actor, by_idx[act_idx])


def test_asymmetric_critic_paired_and_unpaired_rollouts_end_to_end() -> None:
    cfg = TileSeqNetConfig(
        d_model=64, d_seq=32, conv_blocks=1, transformer_layers=1, seq_layers=1, num_heads=4, seq_heads=2
    )
    learner = TileSeqNet(cfg)
    opp = TileSeqNet(cfg)
    priv_critic = PrivilegedCritic(PrivilegedCriticConfig(actor_feat_dim=128, priv_dim=V7_PRIV_DIM, hidden_dim=64))
    vec = _PyPrivVecEnv(num_envs=2)
    device = torch.device("cpu")

    batch_p, stats_p, next_seed = _collect_paired_rollout_games(
        vec_env=vec,
        learner=learner,
        opponent=opp,
        num_envs=2,
        target_games=2,
        seed_cursor=990001,
        learner_seats_per_table=2,
        gamma=0.995,
        gae_lambda=0.95,
        paired_adv_weight=0.45,
        paired_adv_decay=0.85,
        device=device,
        use_amp=False,
        amp_dtype=None,
        priv_critic=priv_critic,
    )
    assert stats_p["games"] == 2 and stats_p["samples"] > 0
    assert batch_p["priv_obs"].shape == (stats_p["samples"], V7_PRIV_DIM)
    assert np.isfinite(batch_p["advantages"]).all()
    assert np.isfinite(batch_p["returns"]).all()

    batch_u, stats_u, _ = _collect_rollout_games(
        vec_env=vec,
        learner=learner,
        opponent=opp,
        num_envs=2,
        target_games=2,
        seed_cursor=next_seed,
        learner_seats_per_table=2,
        gamma=0.995,
        gae_lambda=0.95,
        device=device,
        use_amp=False,
        amp_dtype=None,
        rng=random.Random(7),
        priv_critic=priv_critic,
    )
    assert stats_u["games"] == 2 and stats_u["samples"] > 0
    assert batch_u["priv_obs"].shape == (stats_u["samples"], V7_PRIV_DIM)
