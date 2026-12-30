"""Unit & integration tests for Gen3 Flywheel upgrades:
1. Flamingo `tanh(gate)` 27x72 Tile-to-History Cross-Attention (`enable_cross_attn=True`)
   exact step-0 weight-transplant equivalence & non-zero first-step gradient flow.
2. Bit-exact equivalence between GPU `extract_oracle_targets_from_privileged(priv_t, tile_t, glob_t)`
   and engine `extract_oracle_labels(state, actor)` across full multi-phase Mahjong games.
3. `forward_with_features_and_aux` single-pass parity.
"""
from __future__ import annotations

import numpy as np
import torch

from assistant.recorder import PublicRecorder
from engine.game import Game
from learning.models.privileged_critic import encode_v7_privileged_from_game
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
from policies.decision_boundary import choose_policy_action
from policies.rule_policy import RulePolicy
from policies.tile_seq_policy import encode_v7_from_game
from tools.generate_v7_sl_data import extract_oracle_labels
from tools.train_v7_ppo import extract_oracle_targets_from_privileged
from tools.train_v7_sl import _compute_aux_loss


def _sample_batch(bsz: int = 4):
    torch.manual_seed(7)
    tile_obs = torch.randn(bsz, V7_NUM_TILES, V7_TILE_DIM)
    global_obs = torch.randn(bsz, V7_GLOBAL_DIM)
    seq_tiles = torch.full((bsz, V7_SEQ_LEN), V7_PAD_TILE, dtype=torch.long)
    seq_tiles[1:, :8] = torch.randint(0, 27, (bsz - 1, 8))  # row 0 all-PAD opening check!
    seq_meta = torch.randn(bsz, V7_SEQ_LEN, V7_SEQ_META_DIM)
    legal_mask = torch.ones(bsz, V7_ACTION_SIZE, dtype=torch.bool)
    return tile_obs, global_obs, seq_tiles, seq_meta, legal_mask


def test_cross_attn_zero_gate_transplant_equivalence_and_gradient_flow() -> None:
    base_cfg = TileSeqNetConfig(
        d_model=64,
        d_seq=32,
        conv_blocks=1,
        transformer_layers=1,
        seq_layers=1,
        num_heads=4,
        seq_heads=2,
        dropout=0.0,
        enable_aux_heads=True,
        enable_cross_attn=False,
    )
    gen3_cfg = TileSeqNetConfig(
        d_model=64,
        d_seq=32,
        conv_blocks=1,
        transformer_layers=1,
        seq_layers=1,
        num_heads=4,
        seq_heads=2,
        dropout=0.0,
        enable_aux_heads=True,
        enable_cross_attn=True,
    )
    base_net = TileSeqNet(base_cfg).eval()
    gen3_net = TileSeqNet(gen3_cfg).eval()

    incompat = gen3_net.load_state_dict(base_net.state_dict(), strict=False)
    assert all(k.startswith("cross_history.") for k in incompat.missing_keys)
    assert not incompat.unexpected_keys

    batch = _sample_batch(4)
    with torch.no_grad():
        out_base = base_net.forward_with_aux(*batch)
        out_gen3 = gen3_net.forward_with_aux(*batch)
        out_feat, feat_g = gen3_net.forward_with_features_and_aux(*batch)

    # At step 0 (`attn_gate == 0`, `ffn_gate == 0`), Gen3 output must equal Gen2 to float precision
    assert torch.allclose(out_base.policy_logits, out_gen3.policy_logits, atol=1e-6)
    assert torch.allclose(out_base.value, out_gen3.value, atol=1e-6)
    assert torch.allclose(out_base.dealin_logits, out_gen3.dealin_logits, atol=1e-6)
    assert torch.allclose(out_gen3.policy_logits, out_feat.policy_logits, atol=1e-6)
    assert feat_g.shape == (4, 128)

    # Step 1 backward pass must deliver non-zero gradient to `attn_gate` and `ffn_gate`,
    # and step 2 must deliver non-zero gradient to `cross_attn` projections
    opt = torch.optim.AdamW(gen3_net.parameters(), lr=1e-2)
    gen3_net.train()
    for step in range(2):
        opt.zero_grad()
        out, _ = gen3_net.forward_with_features_and_aux(*batch)
        loss = out.policy_logits[:, :10].pow(2).mean() + out.value.pow(2).mean()
        loss.backward()
        if step == 0:
            assert gen3_net.cross_history is not None
            assert gen3_net.cross_history.attn_gate.grad is not None
            assert float(gen3_net.cross_history.attn_gate.grad.abs().item()) > 0.0
        else:
            assert gen3_net.cross_history is not None
            assert gen3_net.cross_history.kv_proj[0].weight.grad is not None
            assert float(gen3_net.cross_history.kv_proj[0].weight.grad.abs().sum().item()) > 0.0
        opt.step()


def test_privileged_tensor_oracle_reconstruction_matches_engine_labels_bit_for_bit() -> None:
    pol = RulePolicy()
    checked_play_steps = 0

    for seed in (101, 202, 303):
        game = Game(seed=seed, dealer=seed % 4)
        game.reset()
        rec = PublicRecorder(game)

        steps = 0
        while not game.state.finished and steps < 300:
            actor = next_actor(game)
            if actor is None:
                break
            legal = game.legal_actions(actor)
            tile_np, glob_np, _st, _sm, _mk = encode_v7_from_game(game.state, rec, actor, legal)
            priv_np = encode_v7_privileged_from_game(game.state, actor)
            gt_deal, gt_loc, gt_tp, gt_pure, gt_act = extract_oracle_labels(game.state, actor)

            priv_t = torch.from_numpy(priv_np).unsqueeze(0)
            tile_t = torch.from_numpy(tile_np).unsqueeze(0)
            glob_t = torch.from_numpy(glob_np).unsqueeze(0)
            ph_t, (r_deal, r_loc, r_tp, r_pure, r_act) = extract_oracle_targets_from_privileged(
                priv_t, tile_t, glob_t
            )

            assert np.array_equal(r_deal[0].numpy().astype(np.uint8), gt_deal)
            assert np.array_equal(r_tp[0].numpy().astype(np.uint8), gt_tp)
            assert np.array_equal(r_act[0].numpy().astype(np.uint8), gt_act)
            assert np.array_equal(r_pure[0].numpy().astype(np.uint8), gt_pure)
            if game.state.phase == "play":
                assert int(ph_t[0].item()) in (2, 3)
                assert np.array_equal(r_loc[0].numpy().astype(np.uint8), gt_loc)
                checked_play_steps += 1
            else:
                assert int(ph_t[0].item()) in (0, 1)

            act = choose_policy_action(game.state, actor, pol).action
            rec.step(actor, act)
            steps += 1

    assert checked_play_steps >= 100


def test_online_ppo_aux_loss_runs_cleanly_on_reconstructed_targets() -> None:
    cfg = TileSeqNetConfig(
        d_model=64,
        d_seq=32,
        conv_blocks=1,
        transformer_layers=1,
        seq_layers=1,
        num_heads=4,
        seq_heads=2,
        enable_aux_heads=True,
        enable_cross_attn=True,
    )
    net = TileSeqNet(cfg)
    tile_obs, global_obs, seq_tiles, seq_meta, legal_mask = _sample_batch(6)
    global_obs[:, :5] = 0.0
    global_obs[:, 2] = 1.0   # play_discard phase
    global_obs[:, 16:19] = 0.0

    priv_t = torch.zeros(6, 144)
    priv_t[:, 81:108] = 0.5  # 2 copies in wall
    priv_t[:, 0:27] = 0.25   # 1 copy in next
    priv_t[:, 108] = 1.0
    priv_t[:, 135] = 1.0
    priv_t[:, 136] = 1.0

    out_aux, feat_g = net.forward_with_features_and_aux(
        tile_obs, global_obs, seq_tiles, seq_meta, legal_mask=legal_mask
    )
    ph_t, oracle_t = extract_oracle_targets_from_privileged(priv_t, tile_obs, global_obs)
    aux_loss, parts = _compute_aux_loss(
        out_aux, ph_t, oracle_t, w_dealin=1.0, w_loc=0.6, w_tenpai=0.5, w_pure=0.5
    )
    assert torch.isfinite(aux_loss) and float(aux_loss.item()) > 0.0
    assert feat_g.shape == (6, 128)
    assert set(parts.keys()) == {"dealin", "loc", "tenpai", "pure"}
