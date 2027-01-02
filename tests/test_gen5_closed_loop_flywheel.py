"""Unit tests for Gen5 Closed-Loop Flywheel:
1. Bit-for-bit Step-0 equivalence when transplanting V8 Gen4 into Gen5 (7th qidu head + Belief-Feedback).
2. Non-zero step-1 gradient flow through Flamingo `tanh(0)` belief-feedback gates & 7th qidu head.
3. Exact bit-for-bit equivalence between Python `extract_qidu_oracle_labels` and GPU `extract_oracle_targets_from_privileged`.
4. Vectorized GPU Human-Archetype opponent perturbation (`_apply_gpu_archetype_logits`) direction & legal-mask invariants.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from assistant.recorder import PublicRecorder
from engine.game import Game
from engine.hand import Hand
from engine.tiles import Suit, parse_tile
from learning.models.tile_seq_net import (
    V7_ACTION_SIZE,
    V7_NUM_TILES,
    V8_GLOBAL_DIM,
    V8_SEQ_LEN,
    V8_SEQ_META_DIM,
    V8_TILE_DIM,
    TileSeqNet,
    TileSeqNetConfig,
    transplant_weights_into_model,
)
from policies.tile_seq_policy import encode_v8_from_game
from tools.generate_v7_sl_data import extract_oracle_labels, extract_qidu_oracle_labels
from tools.train_v7_ppo import (
    _apply_gpu_archetype_logits,
    _seat_persona_id,
    extract_oracle_targets_from_privileged,
)
from tools.train_v7_sl import _compute_aux_loss


def test_gen5_belief_feedback_step0_lossless_transplant_and_grad_flow():
    """Transplanting V8 Gen4 weights into Gen5 (`enable_belief_feedback=True, enable_qidu_aux_head=True`)
    must produce 0.000000 difference at Step 0 while flowing non-zero gradients on Step 1."""
    cfg_v8 = TileSeqNetConfig(
        global_dim=V8_GLOBAL_DIM,
        seq_len=V8_SEQ_LEN,
        seq_meta_dim=V8_SEQ_META_DIM,
        d_model=64,
        d_seq=32,
        conv_blocks=1,
        transformer_layers=1,
        seq_layers=1,
        num_heads=4,
        seq_heads=4,
        dropout=0.0,
        enable_aux_heads=True,
        enable_cross_attn=True,
        enable_gen4_aux_heads=True,
        enable_next_opp_head=True,
    )
    cfg_g5 = TileSeqNetConfig(
        **{
            **cfg_v8.to_dict(),
            "enable_qidu_aux_head": True,
            "enable_belief_feedback": True,
        }
    )
    m_v8 = TileSeqNet(cfg_v8).eval()
    m_g5 = TileSeqNet(cfg_g5).eval()
    stats = transplant_weights_into_model(m_g5, m_v8.state_dict())
    assert stats["copied"] > 0 and stats["new_keys"] > 0

    bsz = 4
    tile_obs = torch.randn(bsz, V7_NUM_TILES, V8_TILE_DIM)
    glob_obs = torch.randn(bsz, V8_GLOBAL_DIM)
    seq_tiles = torch.randint(0, 28, (bsz, V8_SEQ_LEN))
    seq_meta = torch.randn(bsz, V8_SEQ_LEN, V8_SEQ_META_DIM)
    mask = torch.ones(bsz, V7_ACTION_SIZE, dtype=torch.bool)

    with torch.no_grad():
        o8 = m_v8.forward_with_aux(tile_obs, glob_obs, seq_tiles, seq_meta, legal_mask=mask)
        o5 = m_g5.forward_with_aux(tile_obs, glob_obs, seq_tiles, seq_meta, legal_mask=mask)
        assert torch.allclose(o8.policy_logits, o5.policy_logits, atol=1e-6)
        assert torch.allclose(o8.value, o5.value, atol=1e-6)
        assert o5.opp_qidu_logits is not None and o5.opp_qidu_logits.shape == (bsz, 3)

    # Verify Step-1 gradient flows into belief_tile_gate, belief_glob_gate, and aux_opp_qidu_head
    m_g5.train()
    out = m_g5.forward_with_aux(tile_obs, glob_obs, seq_tiles, seq_meta, legal_mask=mask)
    act = torch.zeros(bsz, dtype=torch.long)
    ploss = F.cross_entropy(out.policy_logits, act)
    vloss = out.value.pow(2).mean()
    ph_t = torch.full((bsz,), 2, dtype=torch.long)
    oracle_t = (
        torch.zeros(bsz, 27),
        torch.ones(bsz, 27, 4),
        torch.zeros(bsz, 3),
        torch.zeros(bsz, 3, 3),
        torch.ones(bsz, 3),
        torch.zeros(bsz, 27),
        torch.zeros(bsz, 27),
        torch.zeros(bsz, dtype=torch.long),
        torch.tensor([[1.0, 0.0, 1.0]] * bsz),
    )
    auxloss, parts = _compute_aux_loss(
        out,
        ph_t,
        oracle_t,
        w_dealin=1.0,
        w_loc=0.6,
        w_tenpai=0.5,
        w_pure=0.5,
        w_pong_trap=0.5,
        w_big_dealin=0.8,
        w_next_opp=0.3,
        w_qidu=0.5,
    )
    assert "qidu" in parts
    (ploss + vloss + auxloss).backward()
    assert m_g5.belief_tile_gate.grad is not None and m_g5.belief_tile_gate.grad.abs().item() > 0.0
    assert m_g5.belief_glob_gate.grad is not None and m_g5.belief_glob_gate.grad.abs().item() > 0.0
    assert m_g5.aux_opp_qidu_head.weight.grad is not None and m_g5.aux_opp_qidu_head.weight.grad.abs().sum().item() > 0.0


def test_python_and_gpu_qidu_oracle_labels_match_bit_for_bit():
    """Verify `extract_qidu_oracle_labels` (SL) matches `extract_oracle_targets_from_privileged` (PPO)."""
    game = Game(seed=505)
    st = game.reset()
    st.phase = "play"
    st.current_player = 0
    st.void_suits = [Suit.WAN, Suit.WAN, Suit.TIAO, Suit.BING]
    # Seat 1 (rel 0): 0 melds, 0 void (WAN), 6 pairs -> qidu = 1!
    st.hands[1] = Hand.from_strings("1T 1T 3T 3T 7T 7T 2B 2B 5B 5B 8B 8B 9B".split())
    # Seat 2 (rel 1): 0 melds, 6 pairs BUT holds 1 void tile (1T) -> qidu = 0!
    st.hands[2] = Hand.from_strings("1W 1W 3W 3W 7W 7W 2B 2B 5B 5B 8B 8B 1T".split())
    # Seat 3 (rel 2): 0 melds, only 3 pairs -> qidu = 0!
    st.hands[3] = Hand.from_strings("1W 1W 2W 3W 4W 5W 6W 2T 2T 5T 5T 7T 8T".split())

    rec = PublicRecorder(game)
    py_qd = extract_qidu_oracle_labels(st, actor=0)
    assert list(py_qd) == [1, 0, 0]

    tile_np, glob_np, _, _, _ = encode_v8_from_game(st, rec, 0, game.legal_actions(0))
    _, o_loc, o_tp, o_pure, _ = extract_oracle_labels(st, 0)
    # Build 144-dim privileged vector matching Rust encoder_v7_privileged layout
    priv = np.zeros((1, 144), dtype=np.float32)
    for rel_idx, opp in enumerate((1, 2, 3)):
        priv[0, rel_idx * 27 : (rel_idx + 1) * 27] = np.asarray(st.hands[opp].counts, dtype=np.float32) * 0.25
        priv[0, 135 + rel_idx * 3] = float(o_tp[rel_idx])
        priv[0, 136 + rel_idx * 3] = float(o_pure[rel_idx].sum() > 0)
    priv[0, 81:108] = o_loc[:, 0].astype(np.float32) * 0.25

    _, gpu_oracle = extract_oracle_targets_from_privileged(
        torch.from_numpy(priv),
        torch.from_numpy(tile_np).unsqueeze(0),
        torch.from_numpy(glob_np).unsqueeze(0),
        include_qidu=True,
    )
    gpu_qd = gpu_oracle[8][0].numpy().astype(int).tolist()
    assert gpu_qd == [1, 0, 0]


def test_gpu_archetype_perturbation_biases_and_preserves_legal_mask():
    """Verify all 4 GPU personas perturb logits in the right tactical direction while keeping illegal actions -1e9."""
    # Determinism check for cross-rotation deal symmetry
    assert _seat_persona_id(123456, 1, 0.35) == _seat_persona_id(123456, 1, 0.35)
    assert _seat_persona_id(123456, 1, 0.0) == 0

    n = 4
    logits = torch.zeros((n, V7_ACTION_SIZE), dtype=torch.float32)
    tile_t = torch.zeros((n, V7_NUM_TILES, V8_TILE_DIM), dtype=torch.float32)
    glob_t = torch.zeros((n, V8_GLOBAL_DIM), dtype=torch.float32)
    mask_t = torch.zeros((n, V7_ACTION_SIZE), dtype=torch.bool)

    # Row 0: flush persona (1) with 9 Tiao tiles + 1 Bing off-suit tile (void=WAN)
    tile_t[0, 0:9, 26] = 1.0  # void WAN
    tile_t[0, 9:18, 4] = 0.25  # nine 1..9T tiles (1 each)
    tile_t[0, 18, 4] = 0.25    # one 1B off-suit tile
    mask_t[0, [9, 18]] = True  # legal: discard 1T (9) vs discard 1B (18)

    # Row 1: qidu persona (2) with 4 pairs + singletons (0 melds)
    for ti in (9, 11, 13, 15):
        tile_t[1, ti, 4] = 0.50  # 2 copies
        tile_t[1, ti, 1] = 1.0
    tile_t[1, 18, 4] = 0.25      # singleton 1B
    mask_t[1, [9, 18, 27 + 9]] = True  # discard pair 1T (9), discard single 1B (18), or pong 1T (36)

    # Row 2: greed persona (3) with wall=36 and both WIN(54) & PASS(57) legal
    glob_t[2, 5] = 36.0 / 108.0
    mask_t[2, [54, 57]] = True

    # Row 3: pong persona (4) with legal PONG(36) vs PASS(57)
    mask_t[3, [36, 57]] = True

    personas = np.array([1, 2, 3, 4], dtype=np.int64)
    out = _apply_gpu_archetype_logits(logits, tile_t, glob_t, mask_t, personas)

    # Illegal actions must stay strictly masked at -1e9
    assert torch.all(out[~mask_t] <= -1e8)
    # Row 0 (flush): prefers discarding off-suit 1B (18) over dominant Tiao 1T (9)
    assert out[0, 18] > out[0, 9] + 1.5
    # Row 1 (qidu): prefers discarding singleton 1B (18) over pair 1T (9), and suppresses pong (36)
    assert out[1, 18] > out[1, 9] + 2.0
    assert out[1, 36] < -1.5
    # Row 2 (greed): boosts PASS(57) over WIN(54)
    assert out[2, 57] > out[2, 54] + 1.5
    # Row 3 (pong): boosts PONG(36) over PASS(57)
    assert out[3, 36] > out[3, 57] + 1.2
