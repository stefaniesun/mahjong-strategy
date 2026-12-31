"""Unit & compatibility tests for Gen4 Foundation & Generational Paired Diagnostic:
1. 100% backward compatibility: `enable_gen4_aux_heads=False` preserves exact Gen2/Gen3 state_dict & output.
2. Exact step-0 weight transplant from Gen3 (`enable_cross_attn=True, enable_gen4_aux_heads=False`)
   to Gen4 (`enable_gen4_aux_heads=True`), plus non-zero gradients for `aux_pong_trap_head` & `aux_big_dealin_head`.
3. Exact ground-truth verification of `extract_gen4_oracle_labels` (pong-into-tenpai traps & >=2-fan big deal-ins).
4. `_compute_aux_loss` compatibility with both 5-tuple (Gen2/Gen3 online PPO) and 7-tuple (Gen4 SL) oracle targets.
5. `compare_arena_policies` paired attribution sum invariant (`sum(breakdown diffs) == score diff`) & focus ranking.
"""
from __future__ import annotations

import torch

from engine.config import RuleConfig
from engine.gang import GangKind, GangRecord
from engine.hand import Hand
from engine.state import GameState
from engine.tiles import Suit, parse_tile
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
from policies.tile_seq_policy import encode_v7_from_game
from tools.generate_v7_sl_data import extract_gen4_oracle_labels
from tools.promote_v7_gen import compare_arena_policies
from tools.train_v7_sl import _compute_aux_loss


def _sample_batch(bsz: int = 4):
    torch.manual_seed(11)
    tile_obs = torch.randn(bsz, V7_NUM_TILES, V7_TILE_DIM)
    global_obs = torch.randn(bsz, V7_GLOBAL_DIM)
    seq_tiles = torch.full((bsz, V7_SEQ_LEN), V7_PAD_TILE, dtype=torch.long)
    seq_tiles[:, :6] = torch.randint(0, 27, (bsz, 6))
    seq_meta = torch.randn(bsz, V7_SEQ_LEN, V7_SEQ_META_DIM)
    legal_mask = torch.ones(bsz, V7_ACTION_SIZE, dtype=torch.bool)
    return tile_obs, global_obs, seq_tiles, seq_meta, legal_mask


def test_gen4_aux_heads_default_off_and_gen3_transplant_parity() -> None:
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
        enable_gen4_aux_heads=False,
    )
    gen4_cfg = TileSeqNetConfig(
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
        enable_gen4_aux_heads=True,
    )
    gen3_net = TileSeqNet(gen3_cfg).eval()
    gen4_net = TileSeqNet(gen4_cfg).eval()

    # Gen3 must not contain any gen4 head parameters
    assert not any("pong_trap" in k or "big_dealin" in k for k in gen3_net.state_dict())

    incompat = gen4_net.load_state_dict(gen3_net.state_dict(), strict=False)
    assert set(incompat.missing_keys) == {
        "aux_pong_trap_head.weight",
        "aux_pong_trap_head.bias",
        "aux_big_dealin_head.weight",
        "aux_big_dealin_head.bias",
    }
    assert not incompat.unexpected_keys

    batch = _sample_batch(4)
    with torch.no_grad():
        out3 = gen3_net.forward_with_aux(*batch)
        out4 = gen4_net.forward_with_aux(*batch)
        bel3 = gen3_net.predict_beliefs(*batch[:4])
        bel4 = gen4_net.predict_beliefs(*batch[:4])

    assert out3.pong_trap_logits is None and out3.big_dealin_logits is None
    assert "pong_trap_prob" not in bel3 and "big_dealin_prob" not in bel3
    assert out4.pong_trap_logits is not None and out4.pong_trap_logits.shape == (4, 27)
    assert out4.big_dealin_logits is not None and out4.big_dealin_logits.shape == (4, 27)
    assert bel4["pong_trap_prob"].shape == (4, 27) and bel4["big_dealin_prob"].shape == (4, 27)

    # Exact parity on policy, value, and all 4 Gen3 aux heads
    assert torch.allclose(out3.policy_logits, out4.policy_logits, atol=1e-6)
    assert torch.allclose(out3.value, out4.value, atol=1e-6)
    assert torch.allclose(out3.dealin_logits, out4.dealin_logits, atol=1e-6)
    assert torch.allclose(out3.tile_loc_logits, out4.tile_loc_logits, atol=1e-6)
    assert torch.allclose(out3.opp_tenpai_logits, out4.opp_tenpai_logits, atol=1e-6)
    assert torch.allclose(out3.opp_pure_logits, out4.opp_pure_logits, atol=1e-6)


def test_compute_aux_loss_supports_5tuple_and_7tuple_targets() -> None:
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
        enable_gen4_aux_heads=True,
    )
    net = TileSeqNet(cfg)
    batch = _sample_batch(4)
    out = net.forward_with_aux(*batch)
    ph_t = torch.full((4,), 2, dtype=torch.long)

    o_deal = torch.zeros(4, 27)
    o_deal[:, 0] = 1.0
    o_loc = torch.ones(4, 27, 4)
    o_tp = torch.ones(4, 3)
    o_pure = torch.zeros(4, 3, 3)
    o_act = torch.ones(4, 3)
    o_pt = torch.zeros(4, 27)
    o_pt[:, 5] = 1.0
    o_bd = torch.zeros(4, 27)
    o_bd[:, 0] = 1.0

    # 5-tuple (Gen3 online PPO path) must still run cleanly without touching gen4 heads
    loss5, parts5 = _compute_aux_loss(
        out, ph_t, (o_deal, o_loc, o_tp, o_pure, o_act),
        w_dealin=1.0, w_loc=0.6, w_tenpai=0.5, w_pure=0.5,
    )
    assert torch.isfinite(loss5)
    assert set(parts5.keys()) == {"dealin", "loc", "tenpai", "pure"}

    # 7-tuple (Gen4 SL path) must include pong_trap & big_dealin and backprop cleanly
    loss7, parts7 = _compute_aux_loss(
        out, ph_t, (o_deal, o_loc, o_tp, o_pure, o_act, o_pt, o_bd),
        w_dealin=1.0, w_loc=0.6, w_tenpai=0.5, w_pure=0.5,
        w_pong_trap=0.5, w_big_dealin=0.8,
    )
    assert torch.isfinite(loss7)
    assert set(parts7.keys()) == {"dealin", "loc", "tenpai", "pure", "pong_trap", "big_dealin"}
    loss7.backward()
    assert net.aux_pong_trap_head is not None and net.aux_pong_trap_head.weight.grad is not None
    assert net.aux_big_dealin_head is not None and net.aux_big_dealin_head.weight.grad is not None
    assert float(net.aux_pong_trap_head.weight.grad.abs().sum().item()) > 0.0
    assert float(net.aux_big_dealin_head.weight.grad.abs().sum().item()) > 0.0


def test_extract_gen4_oracle_labels_exact_pong_trap_and_big_dealin() -> None:
    cfg = RuleConfig(base_score=1, max_fan=3)
    # Seat 0 = actor (14 tiles)
    h0 = Hand.from_strings(["1W", "2W", "3W", "4W", "5W", "6W", "7W", "8W", "9W", "2T", "3T", "4T", "5T", "5T"])
    # Seat 1 = UNREADY (1-shanten, void=B): holds pair of 2T and 6T + 2 melds + 13W + 79W;
    # Wait: make an exact 1-shanten hand where ponging 2T -> discard 9W -> tenpai waiting 5T/8T,
    # while ponging 9W is NOT possible (only 1 copy) and 1B is void!
    # 13 tiles: 123W, 456W, 22T, 67T, 88T, 9W -> currently shanten=1 (has 3 pairs/incomplete? wait: 22T+88T+67T+9W -> discard 9W after pong 2T -> 123W 456W [222T] 88T 67T -> waits 5T/8T! Wait: 123W(3)+456W(3)+22T(2)+88T(2)+67T(2)+9W(1)=13 tiles!)
    # Check: is h1 already tenpai? 123W, 456W, 22T, 88T, 67T, 9W -> 2 melds + 67T + 22T + 88T + 9W = 1-shanten (NOT tenpai!)
    # After ponging 2T (or 8T) and discarding 9W: 123W, 456W, [222T], 88T, 67T -> TENPAI waiting 5T/8T!
    h1 = Hand.from_strings(["1W", "2W", "3W", "4W", "5W", "6W", "2T", "2T", "6T", "7T", "8T", "8T", "9W"])
    # Seat 2 = TENPAI pure-suit W (>=2 fan big deal-in!) waiting on 1W, 4W (void=B)
    # 13 tiles: 23W, 456W, 789W, 555W, 99W -> pure W waiting 1W, 4W (>=2 fan!)
    h2 = Hand.from_strings(["2W", "3W", "4W", "5W", "6W", "7W", "8W", "9W", "5W", "5W", "5W", "9W", "9W"])
    # Seat 3 = TENPAI 0-fan pinghu (void=W) waiting on 1B, 4B (NOT big_dealin!)
    h3 = Hand.from_strings(["2B", "3B", "4B", "5B", "6B", "7T", "8T", "9T", "2T", "3T", "4T", "5T", "5T"])

    st = GameState(
        phase="play",
        dealer=0,
        current_player=0,
        hands=[h0, h1, h2, h3],
        void_suits=[Suit.BING, Suit.BING, Suit.BING, Suit.WAN],
        won=[False, False, False, False],
        wall=[parse_tile("1T")],
    )
    pong_trap, big_dealin = extract_gen4_oracle_labels(st, actor=0, cfg=cfg)

    # Seat 1 ponging 2T or 8T enters tenpai; 9W (only 1 copy) & 1B (void) do not
    assert pong_trap[parse_tile("2T").index] == 1
    assert pong_trap[parse_tile("8T").index] == 1
    assert pong_trap[parse_tile("9W").index] == 0
    assert pong_trap[parse_tile("1B").index] == 0

    # Seat 2 pure-W waits 1W / 4W are >=2 fan -> big_dealin == 1
    assert big_dealin[parse_tile("1W").index] == 1
    assert big_dealin[parse_tile("4W").index] == 1
    # Seat 3 0-fan pinghu waits 1B / 4B -> big_dealin == 0
    assert big_dealin[parse_tile("1B").index] == 0
    assert big_dealin[parse_tile("4B").index] == 0


def test_compare_arena_policies_exact_breakdown_attribution() -> None:
    games = []
    for d in range(30):
        # Candidate wins +1.0 more in win_gain and loses 0.5 less in dealin_flush -> exact +1.5 diff
        c_wg = 4.0 if d % 2 == 0 else 2.0
        b_wg = 3.0 if d % 2 == 0 else 1.0
        c_df = -0.5 if d % 3 == 0 else 0.0
        b_df = -2.0 if d % 3 == 0 else 0.0
        c_cj = -0.2 if d % 5 == 0 else 0.0
        b_cj = 0.0
        c_sc = c_wg + c_df + c_cj
        b_sc = b_wg + b_df + b_cj
        games.append(
            {
                "deal_idx": d,
                "seed": 4000000 + d,
                "finished": True,
                "seats": [
                    {
                        "seat": 0,
                        "policy": "v7_ppo",
                        "score": c_sc,
                        "won": c_wg > 0,
                        "dealt_in": int(c_df < 0),
                        "dealt_in_to_flush": int(c_df < 0),
                        "blowup": c_sc <= -8,
                        "unready_end": c_cj < 0,
                        "score_breakdown": {
                            "win_gain": c_wg,
                            "dealin_normal": 0.0,
                            "dealin_flush": c_df,
                            "opp_selfdraw": 0.0,
                            "kong": 0.0,
                            "chajiao": c_cj,
                            "tax_refund": 0.0,
                        },
                    },
                    {
                        "seat": 1,
                        "policy": "v7_sl",
                        "score": b_sc,
                        "won": b_wg > 0,
                        "dealt_in": int(b_df < 0),
                        "dealt_in_to_flush": int(b_df < 0),
                        "blowup": b_sc <= -8,
                        "unready_end": False,
                        "score_breakdown": {
                            "win_gain": b_wg,
                            "dealin_normal": 0.0,
                            "dealin_flush": b_df,
                            "opp_selfdraw": 0.0,
                            "kong": 0.0,
                            "chajiao": b_cj,
                            "tax_refund": 0.0,
                        },
                    },
                ],
            }
        )

    rep = compare_arena_policies(games, "v7_ppo", "v7_sl")
    assert rep["deals"] == 30
    assert rep["has_score_breakdown"] is True
    bd_sum = sum(v["diff"] for v in rep["breakdown"].values())
    assert abs(bd_sum - rep["metrics"]["score"]["diff"]) < 1e-3
    assert rep["breakdown"]["win_gain"]["diff"] == 1.0
    assert rep["breakdown"]["dealin_flush"]["diff"] == 0.5
    assert rep["gen_next_focus"]


def test_encode_v7_masks_midhand_win_scores_and_keeps_public_kong_cash() -> None:
    h0 = Hand.from_strings(["1W", "2W", "3W", "4W", "5W", "6W", "7W", "8W", "9W", "2T", "3T", "4T", "5T", "5T"])
    h1 = Hand.from_strings(["1W", "2W", "3W", "4W", "5W", "6W", "2T", "2T", "6T", "7T", "8T", "8T", "9W"])
    h2 = Hand.from_strings(["2W", "3W", "4W", "5W", "6W", "7W", "8W", "9W", "5W", "5W", "5W", "9W", "9W"])
    h3 = Hand.from_strings(["2B", "3B", "4B", "5B", "6B", "7T", "8T", "9T", "2T", "3T", "4T", "5T", "5T"])

    # Suppose seat 1 won a huge 3-fan hand (+8 from seat 2) -> scores = [0, +8, -8, 0],
    # PLUS seat 0 made a public concealed kong (+2 from each of seats 1,2,3 -> [+6, -2, -2, -2])
    # Total engine scores = [+6, +6, -10, -2], while public kong-only balance = [+6, -2, -2, -2].
    gr = GangRecord(
        gang_id=1,
        gang_player=0,
        gang_type=GangKind.CONCEALED,
        payments=((1, 2), (2, 2), (3, 2)),
    )
    st_small_win = GameState(
        phase="play",
        dealer=0,
        current_player=0,
        hands=[h0, h1, h2, h3],
        void_suits=[Suit.BING, Suit.BING, Suit.BING, Suit.WAN],
        scores=[6, -1, -3, -2],  # +1 pt small win for seat 1
        won=[False, True, False, False],
        wall=[parse_tile("1T")],
        gang_records=[gr],
    )
    st_huge_win = GameState(
        phase="play",
        dealer=0,
        current_player=0,
        hands=[h0, h1, h2, h3],
        void_suits=[Suit.BING, Suit.BING, Suit.BING, Suit.WAN],
        scores=[6, 6, -10, -2],  # +8 pt 3-fan flush win for seat 1
        won=[False, True, False, False],
        wall=[parse_tile("1T")],
        gang_records=[gr],
    )
    _, g_small, _, _, _ = encode_v7_from_game(st_small_win, None, 0, [])
    _, g_huge, _, _, _ = encode_v7_from_game(st_huge_win, None, 0, [])

    # Must be 100% invariant to hidden mid-hand win fan scores!
    assert torch.allclose(torch.from_numpy(g_small[31:35]), torch.from_numpy(g_huge[31:35]), atol=1e-7)
    # Must equal exact public kong cash / 20.0 = [+6, -2, -2, -2] / 20.0
    expected = torch.tensor([6.0, -2.0, -2.0, -2.0]) / 20.0
    assert torch.allclose(torch.from_numpy(g_huge[31:35]), expected, atol=1e-6)

