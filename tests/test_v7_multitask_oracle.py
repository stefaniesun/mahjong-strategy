"""Unit tests for Phase 2 Step 2.1: TileSeqNet 4-head Oracle auxiliary supervision & SL pipeline."""
from __future__ import annotations

import numpy as np
import torch

from engine.game import Game
from engine.hand import Hand
from engine.meld import Meld, MeldKind
from engine.tiles import SUITS, Suit, parse_tile
from engine.ting_check import ting_tiles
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
from tools.generate_v7_sl_data import extract_oracle_labels
from tools.train_v7_sl import _compute_aux_loss


def _dummy_batch(bsz: int = 4):
    tile_obs = torch.randn(bsz, V7_NUM_TILES, V7_TILE_DIM)
    global_obs = torch.randn(bsz, V7_GLOBAL_DIM)
    seq_tiles = torch.full((bsz, V7_SEQ_LEN), V7_PAD_TILE, dtype=torch.long)
    seq_tiles[:, :5] = torch.randint(0, 27, (bsz, 5))
    seq_meta = torch.zeros(bsz, V7_SEQ_LEN, V7_SEQ_META_DIM)
    legal_mask = torch.ones(bsz, V7_ACTION_SIZE, dtype=torch.bool)
    return tile_obs, global_obs, seq_tiles, seq_meta, legal_mask


def test_tile_seq_net_default_is_backward_compatible() -> None:
    cfg = TileSeqNetConfig(d_model=64, d_seq=32, conv_blocks=1, transformer_layers=1, seq_layers=1, num_heads=4, seq_heads=2)
    assert cfg.enable_aux_heads is False
    model = TileSeqNet(cfg)
    assert model.aux_dealin_head is None
    tile_obs, global_obs, seq_tiles, seq_meta, legal_mask = _dummy_batch(3)
    out = model(tile_obs, global_obs, seq_tiles, seq_meta, legal_mask=legal_mask)
    logits, value = out
    assert logits.shape == (3, V7_ACTION_SIZE)
    assert value.shape == (3,)
    aux_out = model.forward_with_aux(tile_obs, global_obs, seq_tiles, seq_meta, legal_mask=legal_mask)
    assert aux_out.dealin_logits is None


def test_tile_seq_net_aux_heads_shapes_probs_and_gradients() -> None:
    cfg = TileSeqNetConfig(
        d_model=64,
        d_seq=32,
        conv_blocks=1,
        transformer_layers=1,
        seq_layers=1,
        num_heads=4,
        seq_heads=2,
        enable_aux_heads=True,
    )
    model = TileSeqNet(cfg)
    tile_obs, global_obs, seq_tiles, seq_meta, legal_mask = _dummy_batch(4)
    out = model.forward_with_aux(tile_obs, global_obs, seq_tiles, seq_meta, legal_mask=legal_mask)
    assert out.policy_logits.shape == (4, V7_ACTION_SIZE)
    assert out.value.shape == (4,)
    assert out.dealin_logits.shape == (4, 27)
    assert out.tile_loc_logits.shape == (4, 27, 4)
    assert out.opp_tenpai_logits.shape == (4, 3)
    assert out.opp_pure_logits.shape == (4, 3, 3)

    beliefs = model.predict_beliefs(tile_obs, global_obs, seq_tiles, seq_meta)
    assert torch.all((beliefs["dealin_prob"] >= 0.0) & (beliefs["dealin_prob"] <= 1.0))
    assert torch.allclose(beliefs["tile_loc_prob"].sum(dim=-1), torch.ones(4, 27), atol=1e-5)
    assert torch.all((beliefs["opp_tenpai_prob"] >= 0.0) & (beliefs["opp_tenpai_prob"] <= 1.0))
    assert torch.all((beliefs["opp_pure_prob"] >= 0.0) & (beliefs["opp_pure_prob"] <= 1.0))

    # Mixed opening (phase=0) + play discard (phase=2) + play response (phase=3) aux loss
    ph = torch.tensor([0, 2, 2, 3], dtype=torch.long)
    o_dealin = torch.randint(0, 2, (4, 27)).float()
    o_loc = torch.randint(0, 3, (4, 27, 4)).float()
    o_tenpai = torch.randint(0, 2, (4, 3)).float()
    o_pure = torch.randint(0, 2, (4, 3, 3)).float()
    o_active = torch.tensor([[0, 0, 0], [1, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=torch.float32)

    aux_loss, parts = _compute_aux_loss(
        out, ph, (o_dealin, o_loc, o_tenpai, o_pure, o_active),
        w_dealin=1.0, w_loc=0.6, w_tenpai=0.5, w_pure=0.5,
    )
    assert torch.isfinite(aux_loss) and float(aux_loss.item()) > 0.0
    assert all(v >= 0.0 for v in parts.values())
    aux_loss.backward()
    assert model.aux_dealin_head.weight.grad is not None
    assert model.aux_tile_loc_head.weight.grad is not None
    assert model.aux_opp_tenpai_head.weight.grad is not None
    assert model.aux_opp_pure_head.weight.grad is not None


def test_extract_oracle_labels_exact_conservation_tenpai_and_pure_suit() -> None:
    game = Game(seed=307)
    st = game.reset()
    # Opening phase -> all zeros
    d0, l0, t0, p0, a0 = extract_oracle_labels(st, actor=0)
    assert a0.sum() == 0 and d0.sum() == 0 and l0.sum() == 0

    st.phase = "play"
    st.void_suits = [Suit.WAN, Suit.TIAO, Suit.WAN, Suit.BING]
    # Seat 1 (rel 0 = next): pure BING tenpai waiting on 1B / 4B (23B + 456B + 789B + 55B + pong 9B)
    st.hands[1] = Hand.from_strings("2B 3B 4B 5B 6B 7B 8B 9B 5B 5B".split())
    st.hands[1].add_meld(Meld(MeldKind.PONG, (parse_tile("9B"),) * 3, exposed=True, from_player=0))
    # Seat 2 (rel 1 = across): mixed T/B non-tenpai
    st.hands[2] = Hand.from_strings("1T 4T 7T 9T 2B 5B 8B 9B 1B 3B 6B 2T 8T".split())
    # Seat 3 (rel 2 = prev): already won -> inactive
    st.won[3] = True
    st.hands[3] = Hand.from_strings("1W 1W 2W 3W 4W 5W 6W 7W 8W 9W".split())

    dealin, tile_loc, opp_tenpai, opp_pure, opp_active = extract_oracle_labels(st, actor=0)
    assert list(opp_active) == [1, 1, 0]
    assert list(opp_tenpai) == [1, 0, 0]
    assert list(opp_pure[0]) == [0, 0, 1]  # Seat 1 pure BING
    assert list(opp_pure[1]) == [0, 0, 0]
    assert list(opp_pure[2]) == [0, 0, 0]  # Won seat masked out

    expected_waits = {t.index for t in ting_tiles(st.hands[1], st.void_suits[1])}
    assert {parse_tile("1B").index, parse_tile("4B").index}.issubset(expected_waits)
    for ti in range(27):
        assert int(dealin[ti]) == (1 if ti in expected_waits else 0)

    # Check wall + 3 opponents' concealed hand counts match tile_loc exactly
    for ti in range(27):
        wall_c = sum(1 for wt in st.wall if wt.index == ti)
        assert int(tile_loc[ti, 0]) == wall_c
        assert int(tile_loc[ti, 1]) == st.hands[1].counts[ti]
        assert int(tile_loc[ti, 2]) == st.hands[2].counts[ti]
        assert int(tile_loc[ti, 3]) == st.hands[3].counts[ti]
