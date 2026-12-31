"""Comprehensive unit & integration tests for Encoder v8 (Full-Action Script + Multi-Rule + Next-Opp)."""
from __future__ import annotations

import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from assistant.recorder import PublicRecorder
from decision_review.neural_advisor import NeuralGen2Advisor
from engine.actions import Action, ActionKind
from engine.config import RuleConfig
from engine.game import Game
from engine.gang import GangKind
from engine.tiles import Suit, full_wall
from learning.models.tile_seq_net import (
    V7_ACTION_SIZE,
    V7_GLOBAL_DIM,
    V7_NUM_TILES,
    V7_SEQ_LEN,
    V7_SEQ_META_DIM,
    V7_TILE_DIM,
    V8_GLOBAL_DIM,
    V8_NEXT_OPP_CLASSES,
    V8_PAD_TILE,
    V8_SEQ_LEN,
    V8_SEQ_META_DIM,
    V8_TILE_DIM,
    TileSeqNet,
    TileSeqNetConfig,
    transplant_weights_into_model,
)
from play.session import next_actor
from policies.tile_seq_policy import (
    TileSeqPolicy,
    encode_v7_from_game,
    encode_v8_from_game,
    engine_action_to_index,
    load_tile_seq_model,
)
from tools.generate_v7_sl_data import (
    _next_opp_event_label,
    _parse_rule_mix,
    _pick_rule_for_seed,
)
from tools.train_v7_sl import _compute_aux_loss


def _play_smart_game(seed: int, cfg: RuleConfig, max_steps: int = 400) -> tuple[Game, PublicRecorder]:
    from policies.shanten import shanten

    game = Game(seed=seed, dealer=seed % 4, config=cfg)
    game.reset()
    rec = PublicRecorder(game)
    steps = 0
    while not game.state.finished and steps < max_steps:
        actor = next_actor(game)
        if actor is None:
            break
        legal = game.legal_actions(actor)
        win_acts = [a for a in legal if a.kind in (ActionKind.WIN, ActionKind.SELF_WIN, ActionKind.ROB_KONG_WIN)]
        claim_acts = [a for a in legal if a.kind in (ActionKind.KONG, ActionKind.PONG)]
        if win_acts:
            act = win_acts[0]
        elif claim_acts:
            act = claim_acts[0]
        elif len(legal) == 1:
            act = legal[0]
        elif legal[0].kind is ActionKind.DISCARD:
            hand = game.state.hands[actor]
            vs = game.state.void_suits[actor]
            best_act = legal[0]
            best_s = 99
            for a in legal:
                if a.tile is None:
                    continue
                hand.remove(a.tile)
                s = shanten(hand, vs)
                hand.add(a.tile)
                if s < best_s:
                    best_s = s
                    best_act = a
            act = best_act
        else:
            act = legal[0]
        rec.step(actor, act)
        steps += 1
    return game, rec


def test_encode_v8_shapes_rules_and_midhand_win_masking():
    cfg_3 = RuleConfig(base_score=1, max_fan=3, self_draw_mode="add_di", ming_gang_each=1, buji_gang_each=0)
    cfg_4 = RuleConfig(base_score=2, max_fan=4, self_draw_mode="add_fan", ming_gang_each=2, buji_gang_each=1)
    cfg_5 = RuleConfig(base_score=1, max_fan=5, self_draw_mode="add_di", ming_gang_each=1, buji_gang_each=0)

    for cfg, exp_flags in [
        (cfg_3, (3 / 6.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.1)),
        (cfg_4, (4 / 6.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.5, 0.2)),
        (cfg_5, (5 / 6.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.1)),
    ]:
        game = Game(seed=101, dealer=0, config=cfg)
        game.reset()
        rec = PublicRecorder(game)
        actor = next_actor(game)
        assert actor is not None
        legal = game.legal_actions(actor)
        tile_obs, glob_obs, seq_t, seq_m, mask = encode_v8_from_game(game.state, rec, actor, legal)

        assert tile_obs.shape == (V7_NUM_TILES, V8_TILE_DIM)
        assert glob_obs.shape == (V8_GLOBAL_DIM,)
        assert seq_t.shape == (V8_SEQ_LEN,)
        assert seq_m.shape == (V8_SEQ_LEN, V8_SEQ_META_DIM)
        assert mask.shape == (V7_ACTION_SIZE,)
        assert np.all(seq_t == V8_PAD_TILE)
        assert np.allclose(glob_obs[48:56], np.asarray(exp_flags, dtype=np.float32), atol=1e-6)

        # Verify strict mid-hand win-score masking: changing state.scores without gang_records must NOT leak into glob_obs[31:35]
        game.state.scores = [24, -8, -8, -8]
        _, glob_after, _, _, _ = encode_v8_from_game(game.state, rec, actor, legal)
        assert np.allclose(glob_after[31:35], 0.0, atol=1e-6)


def test_encode_v8_full_action_timeline_and_next_opp_labels():
    cfg = RuleConfig(base_score=1, max_fan=4, self_draw_mode="add_di")
    seen_kinds: set[int] = set()
    seen_next_opp_buckets: set[str] = set()

    for seed in range(200, 220):
        game, rec = _play_smart_game(seed, cfg, max_steps=400)
        for ev in rec.action_events:
            seen_kinds.add(int(ev[2]))
        if rec.action_events:
            # Verify encoder maps action_events into seq_tiles & seq_meta correctly
            viewer = 0
            tile_obs, glob_obs, seq_t, seq_m, _ = encode_v8_from_game(game.state, rec, viewer, [])
            recent = rec.action_events[-V8_SEQ_LEN:]
            for i, (ev_seat, ev_tile, ev_kind, ev_tsumo, ev_am, ev_seq) in enumerate(recent):
                assert int(seq_t[i]) == int(ev_tile)
                rs = (int(ev_seat) + 4 - viewer) % 4
                assert seq_m[i, rs] == pytest.approx(1.0)
                assert seq_m[i, 4 + ev_kind] == pytest.approx(1.0)
                assert seq_m[i, 11] == pytest.approx(1.0 if ev_tsumo else 0.0)
                assert seq_m[i, 12] == pytest.approx(1.0 if ev_am else 0.0)
                assert seq_m[i, 13] == pytest.approx(min(ev_seq / 128.0, 1.5), abs=1e-5)
            # Verify _next_opp_event_label covers discard (0..26), claim (27..53), win (54), and -1
            for idx in range(len(rec.action_events)):
                lbl = _next_opp_event_label(rec.action_events, idx, viewer)
                assert -1 <= lbl < V8_NEXT_OPP_CLASSES
                if 0 <= lbl < 27:
                    seen_next_opp_buckets.add("discard")
                elif 27 <= lbl < 54:
                    seen_next_opp_buckets.add("claim")
                elif lbl == 54:
                    seen_next_opp_buckets.add("win")
                else:
                    seen_next_opp_buckets.add("none")
        if {0, 1, 5, 6}.issubset(seen_kinds) and {"discard", "claim", "win"}.issubset(seen_next_opp_buckets):
            break

    assert 0 in seen_kinds, "expected discard events"
    assert 1 in seen_kinds, "expected pong events"
    assert (5 in seen_kinds or 6 in seen_kinds), "expected win events"
    assert {"discard", "claim", "win"}.issubset(seen_next_opp_buckets)


def test_v7_to_v8_zero_column_transplant_exact_step0_equivalence():
    torch.manual_seed(7)
    cfg_v7 = TileSeqNetConfig(
        global_dim=V7_GLOBAL_DIM,
        seq_len=V7_SEQ_LEN,
        seq_meta_dim=V7_SEQ_META_DIM,
        d_model=64,
        d_seq=32,
        conv_blocks=1,
        transformer_layers=1,
        seq_layers=1,
        dropout=0.0,
        enable_aux_heads=True,
        enable_cross_attn=True,
        enable_gen4_aux_heads=False,
        enable_next_opp_head=False,
    )
    cfg_v8 = TileSeqNetConfig(
        global_dim=V8_GLOBAL_DIM,
        seq_len=V8_SEQ_LEN,
        seq_meta_dim=V8_SEQ_META_DIM,
        d_model=64,
        d_seq=32,
        conv_blocks=1,
        transformer_layers=1,
        seq_layers=1,
        dropout=0.0,
        enable_aux_heads=True,
        enable_cross_attn=True,
        enable_gen4_aux_heads=True,
        enable_next_opp_head=True,
    )
    assert not cfg_v7.is_v8
    assert cfg_v8.is_v8

    m7 = TileSeqNet(cfg_v7).eval()
    m8 = TileSeqNet(cfg_v8).eval()
    stats = transplant_weights_into_model(m8, m7.state_dict())
    assert stats["expanded"] == 3  # ctx_proj.0.weight, seq_in.0.weight, seq_pos_emb
    assert stats["copied"] > 30
    assert stats["new_keys"] > 0   # gen4 + next_opp heads

    # Construct matching v7 vs v8 inputs with <= 72 discard steps and zeroed new columns
    B = 4
    tile_obs = torch.randn(B, V7_NUM_TILES, V7_TILE_DIM)
    glob_v7 = torch.randn(B, V7_GLOBAL_DIM)
    glob_v8 = torch.zeros(B, V8_GLOBAL_DIM)
    glob_v8[:, :V7_GLOBAL_DIM] = glob_v7
    # Deliberately put non-zero room rules in glob_v8[:, 48:] — zero-column init guarantees exact equivalence!
    glob_v8[:, 48:] = 1.0

    seq_t7 = torch.full((B, V7_SEQ_LEN), V8_PAD_TILE, dtype=torch.long)
    seq_t7[:, :12] = torch.randint(0, 27, (B, 12))
    seq_t8 = torch.full((B, V8_SEQ_LEN), V8_PAD_TILE, dtype=torch.long)
    seq_t8[:, :12] = seq_t7[:, :12]

    seq_m7 = torch.zeros(B, V7_SEQ_LEN, V7_SEQ_META_DIM)
    seq_m7[:, :12, 0] = 1.0
    seq_m7[:, :12, 4:7] = torch.rand(B, 12, 3)

    seq_m8 = torch.zeros(B, V8_SEQ_LEN, V8_SEQ_META_DIM)
    seq_m8[:, :12, :4] = seq_m7[:, :12, :4]
    seq_m8[:, :12, 4] = 1.0  # EV_DISCARD one-hot (multiplied by zero-init columns)
    seq_m8[:, :12, 11:14] = seq_m7[:, :12, 4:7]

    mask = torch.ones(B, V7_ACTION_SIZE, dtype=torch.bool)

    with torch.no_grad():
        o7 = m7.forward_with_aux(tile_obs, glob_v7, seq_t7, seq_m7, legal_mask=mask)
        o8 = m8.forward_with_aux(tile_obs, glob_v8, seq_t8, seq_m8, legal_mask=mask)

    assert torch.allclose(o7.policy_logits, o8.policy_logits, atol=1e-5)
    assert torch.allclose(o7.value, o8.value, atol=1e-5)
    assert torch.allclose(o7.dealin_logits, o8.dealin_logits, atol=1e-5)
    assert torch.allclose(o7.tile_loc_logits, o8.tile_loc_logits, atol=1e-5)
    assert torch.allclose(o7.opp_tenpai_logits, o8.opp_tenpai_logits, atol=1e-5)
    assert torch.allclose(o7.opp_pure_logits, o8.opp_pure_logits, atol=1e-5)
    assert o8.pong_trap_logits is not None and o8.pong_trap_logits.shape == (B, 27)
    assert o8.big_dealin_logits is not None and o8.big_dealin_logits.shape == (B, 27)
    assert o8.next_opp_logits is not None and o8.next_opp_logits.shape == (B, V8_NEXT_OPP_CLASSES)

    # Also verify forward_with_features_and_aux & predict_beliefs
    with torch.no_grad():
        o8_f, feat_g = m8.forward_with_features_and_aux(tile_obs, glob_v8, seq_t8, seq_m8, legal_mask=mask)
        assert feat_g.shape == (B, cfg_v8.d_model * 2)
        assert o8_f.next_opp_logits is not None and o8_f.next_opp_logits.shape == (B, V8_NEXT_OPP_CLASSES)
        beliefs = m8.predict_beliefs(tile_obs, glob_v8, seq_t8, seq_m8)
        assert "next_opp_prob" in beliefs and beliefs["next_opp_prob"].shape == (B, V8_NEXT_OPP_CLASSES)
        assert torch.allclose(beliefs["next_opp_prob"].sum(dim=-1), torch.ones(B), atol=1e-5)
        assert "pong_trap_prob" in beliefs and "big_dealin_prob" in beliefs


def test_rule_mix_parsing_and_deterministic_sampling():
    base = RuleConfig(base_score=1, max_fan=3, self_draw_mode="add_di", ming_gang_each=1, buji_gang_each=0)
    mix = _parse_rule_mix("3:add_di:0.70,4:add_di:0.20,3:add_fan:0.10", base)
    assert len(mix) == 3
    assert sum(w for _, w in mix) == pytest.approx(1.0)

    counts = {(3, "add_di"): 0, (4, "add_di"): 0, (3, "add_fan"): 0}
    for s in range(1000, 2000):
        c1 = _pick_rule_for_seed(mix, s)
        c2 = _pick_rule_for_seed(mix, s)
        assert c1 == c2  # deterministic per seed across mirrored rotations
        counts[(c1.max_fan, c1.self_draw_mode)] += 1

    assert 620 <= counts[(3, "add_di")] <= 780
    assert 140 <= counts[(4, "add_di")] <= 260
    assert 50 <= counts[(3, "add_fan")] <= 150


def test_aux_loss_8tuple_with_next_opp_and_ignore_index():
    torch.manual_seed(11)
    cfg = TileSeqNetConfig(
        global_dim=V8_GLOBAL_DIM,
        seq_len=V8_SEQ_LEN,
        seq_meta_dim=V8_SEQ_META_DIM,
        d_model=32,
        d_seq=16,
        conv_blocks=1,
        transformer_layers=1,
        seq_layers=1,
        dropout=0.0,
        enable_aux_heads=True,
        enable_cross_attn=True,
        enable_gen4_aux_heads=True,
        enable_next_opp_head=True,
    )
    model = TileSeqNet(cfg)
    B = 8
    tile_obs = torch.randn(B, V7_NUM_TILES, V8_TILE_DIM)
    glob_obs = torch.randn(B, V8_GLOBAL_DIM)
    seq_t = torch.randint(0, 28, (B, V8_SEQ_LEN))
    seq_m = torch.randn(B, V8_SEQ_LEN, V8_SEQ_META_DIM)
    mask = torch.ones(B, V7_ACTION_SIZE, dtype=torch.bool)
    out = model.forward_with_aux(tile_obs, glob_obs, seq_t, seq_m, legal_mask=mask)

    ph_t = torch.tensor([0, 1, 2, 2, 2, 3, 3, 2], dtype=torch.long)
    o_dealin = torch.randint(0, 2, (B, 27)).float()
    o_loc = torch.randint(0, 3, (B, 27, 4)).float()
    o_tenpai = torch.randint(0, 2, (B, 3)).float()
    o_pure = torch.randint(0, 2, (B, 3, 3)).float()
    o_active = torch.ones(B, 3)
    o_pt = torch.randint(0, 2, (B, 27)).float()
    o_bd = torch.randint(0, 2, (B, 27)).float()
    o_no = torch.tensor([-1, -1, 5, 30, 54, -1, 12, 0], dtype=torch.long)

    loss, parts = _compute_aux_loss(
        out,
        ph_t,
        (o_dealin, o_loc, o_tenpai, o_pure, o_active, o_pt, o_bd, o_no),
        w_dealin=1.0,
        w_loc=0.6,
        w_tenpai=0.5,
        w_pure=0.5,
        w_pong_trap=0.5,
        w_big_dealin=0.8,
        w_next_opp=0.35,
    )
    assert torch.isfinite(loss) and loss.item() > 0.0
    assert {"dealin", "loc", "tenpai", "pure", "pong_trap", "big_dealin", "next_opp"} == set(parts.keys())
    loss.backward()
    assert model.aux_next_opp_discard_head.weight.grad is not None
    assert model.aux_next_opp_claim_head.weight.grad is not None
    assert model.aux_next_opp_win_head.weight.grad is not None


def test_train_v7_sl_v8_smoke_end_to_end_and_advisor_dispatch(tmp_path: Path):
    """1-epoch V8 SL smoke run transplanting from a v7 checkpoint with policy_mask + all 7 aux heads."""
    # 1. Create a tiny synthetic v7 checkpoint to transplant from
    v7_cfg = TileSeqNetConfig(
        global_dim=V7_GLOBAL_DIM,
        seq_len=V7_SEQ_LEN,
        seq_meta_dim=V7_SEQ_META_DIM,
        d_model=32,
        d_seq=16,
        conv_blocks=1,
        transformer_layers=1,
        seq_layers=1,
        dropout=0.0,
        enable_aux_heads=True,
        enable_cross_attn=True,
    )
    v7_ckpt = tmp_path / "init_v7.pt"
    torch.save(
        {
            "architecture": "tile_seq_v7",
            "encoder_version": "rust.encoder.v7",
            "model_config": v7_cfg.to_dict(),
            "model_state_dict": TileSeqNet(v7_cfg).state_dict(),
            "update": 10,
        },
        v7_ckpt,
    )

    # 2. Build a synthetic v8 shard with policy_mask (half teacher rows, half opponent aux-only rows)
    data_dir = tmp_path / "shards"
    data_dir.mkdir()
    N = 24
    rng = np.random.default_rng(123)
    mask = np.zeros((N, V7_ACTION_SIZE), dtype=np.bool_)
    mask[:, :10] = True
    act = rng.integers(0, 10, size=(N,), dtype=np.int16)
    policy_mask = np.array([1 if i % 2 == 0 else 0 for i in range(N)], dtype=np.uint8)
    phase_id = np.array([2] * 18 + [3] * 6, dtype=np.uint8)
    next_opp = rng.integers(-1, V8_NEXT_OPP_CLASSES, size=(N,), dtype=np.int16)
    next_opp[0] = 5  # guarantee >= 1 valid label

    np.savez_compressed(
        data_dir / "shard_0000.npz",
        tile_obs=rng.normal(size=(N, V7_NUM_TILES, V8_TILE_DIM)).astype(np.float16),
        global_obs=rng.normal(size=(N, V8_GLOBAL_DIM)).astype(np.float16),
        seq_tiles=rng.integers(0, 28, size=(N, V8_SEQ_LEN), dtype=np.uint8),
        seq_meta=rng.normal(size=(N, V8_SEQ_LEN, V8_SEQ_META_DIM)).astype(np.float16),
        legal_mask=mask,
        action_idx=act,
        final_score=rng.normal(size=(N,)).astype(np.float32),
        phase_id=phase_id,
        policy_mask=policy_mask,
        oracle_dealin=rng.integers(0, 2, size=(N, 27), dtype=np.uint8),
        oracle_tile_loc=rng.integers(0, 3, size=(N, 27, 4), dtype=np.uint8),
        oracle_opp_tenpai=rng.integers(0, 2, size=(N, 3), dtype=np.uint8),
        oracle_opp_pure=rng.integers(0, 2, size=(N, 3, 3), dtype=np.uint8),
        oracle_opp_active=np.ones((N, 3), dtype=np.uint8),
        oracle_pong_trap=rng.integers(0, 2, size=(N, 27), dtype=np.uint8),
        oracle_big_dealin=rng.integers(0, 2, size=(N, 27), dtype=np.uint8),
        oracle_next_opp_act=next_opp,
    )

    out_dir = tmp_path / "sl_out"
    cmd = [
        sys.executable,
        "tools/train_v7_sl.py",
        "--data-dir", str(data_dir),
        "--out", str(out_dir),
        "--epochs", "1",
        "--batch-size", "8",
        "--d-model", "32",
        "--d-seq", "16",
        "--conv-blocks", "1",
        "--transformer-layers", "1",
        "--seq-layers", "1",
        "--dropout", "0.0",
        "--enable-cross-attn",
        "--enable-gen4-aux",
        "--enable-next-opp",
        "--init-weights", str(v7_ckpt),
        "--device", "cpu",
        "--no-amp",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "expanded_v7_to_v8=3" in res.stdout

    best_ckpt = out_dir / "best_v7_sl.pt"
    assert best_ckpt.is_file()
    raw = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    assert raw["encoder_version"] == "rust.encoder.v8"

    model, _meta = load_tile_seq_model(best_ckpt, "cpu")
    assert model.config.is_v8
    assert model.config.enable_gen4_aux_heads
    assert model.config.enable_next_opp_head

    # Verify TileSeqPolicy & NeuralGen2Advisor auto-dispatch v8 seamlessly on live Python Game
    pol = TileSeqPolicy(best_ckpt, device="cpu")
    assert pol.is_v8
    adv = NeuralGen2Advisor(ppo_path=best_ckpt)
    assert adv.available and adv.unified_beliefs
    game = Game(seed=55, dealer=0, config=RuleConfig(max_fan=4, self_draw_mode="add_fan"))
    game.reset()
    rec = PublicRecorder(game)
    actor = next_actor(game)
    assert actor is not None
    legal = game.legal_actions(actor)
    chosen = pol.choose_from_game(game.state, rec, actor, legal)
    assert chosen in legal
    advice = pol.advise_from_game(game.state, rec, actor, legal)
    assert advice["top"] and advice["num_legal"] == len(legal)


def test_rust_vs_python_encode_v8_bit_exactness():
    """Verify Rust `encode_v8` matches Python `encode_v8_from_game` 1:1 across full multi-rule games.

    Automatically skipped if the local `mahjong_rust` wheel predates `encode_v8`;
    always runs on Colab Cell 2 right after compiling `mahjong_rust`.
    """
    mahjong_rust = pytest.importorskip("mahjong_rust")
    if not hasattr(mahjong_rust, "v8_dims"):
        pytest.skip("Installed mahjong_rust binary does not include encoder.v8 yet")

    assert mahjong_rust.v8_dims() == (
        V7_NUM_TILES,
        V8_TILE_DIM,
        V8_GLOBAL_DIM,
        V8_SEQ_LEN,
        V8_SEQ_META_DIM,
        V7_ACTION_SIZE,
    )

    configs = [
        RuleConfig(base_score=1, max_fan=3, self_draw_mode="add_di", ming_gang_each=1, buji_gang_each=0),
        RuleConfig(base_score=2, max_fan=4, self_draw_mode="add_fan", ming_gang_each=2, buji_gang_each=1),
    ]
    checked_steps = 0
    for c_idx, cfg in enumerate(configs):
        for seed in (300 + c_idx * 10, 301 + c_idx * 10, 302 + c_idx * 10):
            dealer = seed % 4
            py_rng_clone = random.Random(seed)
            raw_wall = full_wall()
            py_rng_clone.shuffle(raw_wall)
            raw_wall_indices = [t.index for t in raw_wall]
            dice = (py_rng_clone.randint(1, 6), py_rng_clone.randint(1, 6))

            py_game = Game(seed=seed, dealer=dealer, config=cfg)
            py_game.reset()
            rec = PublicRecorder(py_game)
            rs_game = mahjong_rust.RustGame(
                base_score=cfg.base_score,
                max_fan=cfg.max_fan,
                self_draw_mode=cfg.self_draw_mode,
                ming_gang_each=cfg.ming_gang_each,
                buji_gang_each=cfg.buji_gang_each,
            )
            rs_game.reset_from_wall(raw_wall_indices, dealer, dice)

            act_rng = random.Random(seed * 31 + 7)
            steps = 0
            while not py_game.state.finished and steps < 500:
                actor = next_actor(py_game)
                assert actor == rs_game.next_actor()
                if actor is None:
                    break
                legal = py_game.legal_actions(actor)

                py_t, py_g, py_st, py_sm, py_m = encode_v8_from_game(py_game.state, rec, actor, legal)
                rs_t, rs_g, rs_st, rs_sm, rs_m = rs_game.encode_v8(actor)

                assert np.allclose(
                    py_t, np.asarray(rs_t, dtype=np.float32).reshape(V7_NUM_TILES, V8_TILE_DIM), atol=1e-5
                ), f"tile_obs mismatch at seed={seed} step={steps}"
                assert np.allclose(
                    py_g, np.asarray(rs_g, dtype=np.float32), atol=1e-5
                ), f"global_obs mismatch at seed={seed} step={steps}"
                assert np.array_equal(
                    py_st, np.asarray(rs_st, dtype=np.int64)
                ), f"seq_tiles mismatch at seed={seed} step={steps}"
                assert np.allclose(
                    py_sm, np.asarray(rs_sm, dtype=np.float32).reshape(V8_SEQ_LEN, V8_SEQ_META_DIM), atol=1e-5
                ), f"seq_meta mismatch at seed={seed} step={steps}"
                assert np.array_equal(
                    py_m, np.asarray(rs_m, dtype=np.bool_)
                ), f"legal_mask mismatch at seed={seed} step={steps}"
                assert len(rec.action_events) == rs_game.action_event_count

                preferred = [
                    a for a in legal
                    if a.kind in (ActionKind.WIN, ActionKind.SELF_WIN, ActionKind.ROB_KONG_WIN, ActionKind.KONG, ActionKind.PONG)
                ]
                act = act_rng.choice(preferred) if preferred else act_rng.choice(legal)
                act_idx = engine_action_to_index(act)
                rec.step(actor, act)
                rs_game.step_index(actor, act_idx)
                steps += 1
                checked_steps += 1

    assert checked_steps > 200
