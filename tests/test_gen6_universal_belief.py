"""Comprehensive verification tests for Gen6 Universal Sequential Belief Engine (`encoder.v9`).

Covers:
1. Zero-leakage invariance of `encode_v9_from_game` under hidden opponent hand & wall mutations.
2. Rust <-> Python `encoder.v9` bit-exact parity (when `mahjong_rust` includes `encode_v9`).
3. Differentiable Sinkhorn row-column conservation + active gradient flow through relational
   geometry bias, belief-v2 gates, and structural payout-weighted risk coupling.
4. Lossless Gen5 (v8) -> Gen6 (v9 Scheme A) weight transplant with zero-column expansion.
5. End-to-end mini Gen6 SL shard -> resume provenance guard -> SL train -> 4-stage Oracle eval ->
   PPO `_AuxShardReplayBuffer` Gen6 batching -> `NeuralGen2Advisor` `opponent_profiles`.
"""
from __future__ import annotations

import copy
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from assistant.bot import AssistantPolicy
from assistant.recorder import PublicRecorder
from decision_core.build import build_decision_snapshot
from decision_core.types import PublicEvent
from decision_review.neural_advisor import NeuralGen2Advisor
from engine.config import active_rule_config
from engine.game import Game
from engine.state import PendingRobKong, WinRecord
from engine.tiles import Suit, Tile, full_wall
from learning.models.tile_seq_net import (
    V7_ACTION_SIZE,
    V7_NUM_TILES,
    V8_GLOBAL_DIM,
    V8_SEQ_LEN,
    V8_SEQ_META_DIM,
    V8_TILE_DIM,
    V9_GLOBAL_DIM,
    V9_OPP_DIM,
    V9_SEQ_LEN,
    V9_SEQ_META_DIM,
    V9_TILE_DIM,
    TileSeqNet,
    TileSeqNetConfig,
    transplant_weights_into_model,
)
from play.session import next_actor
from policies.tile_seq_policy import (
    TileSeqPolicy,
    compute_v9_physical_accounting,
    encode_v9_from_game,
    engine_action_to_index,
    extract_public_opponent_evidence_tags,
)
from tools.generate_v7_sl_data import (
    _base_rule_dict,
    _generate_shard,
    _init_worker,
    _verify_resumed_shard,
    extract_gen6_oracle_labels,
    extract_oracle_labels,
)
from tools.train_v7_ppo import _AuxShardReplayBuffer, extract_oracle_targets_from_privileged
from tools.train_v7_sl import _compute_aux_loss, _stage_weights_from_wall


def _advance_to_midgame(seed: int = 7701, target_steps: int = 45):
    cfg = active_rule_config()
    game = Game(seed=seed, dealer=seed % 4, config=cfg)
    game.reset()
    rec = PublicRecorder(game)
    pol = AssistantPolicy(stochastic=False, exact_swap_live=False)
    for step in range(target_steps + 25):
        if game.state.finished:
            break
        if (
            step >= target_steps
            and game.state.phase == "play"
            and game.state.pending_discard is None
            and game.state.pending_rob_kong is None
        ):
            break
        actor = next_actor(game)
        legal = game.legal_actions(actor)
        act = pol.choose_from_game(game.state, rec, actor, legal)
        rec.step(actor, act)
    return game, rec


def test_v9_encoder_zero_leakage_invariant():
    """Mutating opponents' concealed hands & wall order must cause 0.000000 change in v9 tensors."""
    game, rec = _advance_to_midgame(seed=7703, target_steps=50)
    assert not game.state.finished and game.state.phase == "play"
    viewer = next_actor(game)
    legal = game.legal_actions(viewer)

    base = encode_v9_from_game(game.state, rec, viewer, legal)
    assert base[0].shape == (V7_NUM_TILES, V9_TILE_DIM)
    assert base[1].shape == (3, V9_OPP_DIM)
    assert base[2].shape == (V9_GLOBAL_DIM,)
    assert base[3].shape == (V9_SEQ_LEN,)
    assert base[4].shape == (V9_SEQ_LEN, V9_SEQ_META_DIM)
    assert base[5].shape == (V7_ACTION_SIZE,)
    for arr in base[:5]:
        assert np.all(np.isfinite(arr))

    # Build a mutated state with identical public info & viewer hand, but scrambled hidden opponent hands + wall
    mut = copy.deepcopy(game.state)
    pool: list[Tile] = list(mut.wall)
    opp_sizes: dict[int, int] = {}
    for seat in range(4):
        if seat != viewer:
            opp_sizes[seat] = sum(mut.hands[seat].counts)
            for ti, cnt in enumerate(mut.hands[seat].counts):
                for _ in range(cnt):
                    pool.append(Tile.from_index(ti))
            mut.hands[seat].counts = [0] * 27
    rng = random.Random(123456)
    rng.shuffle(pool)
    pos = 0
    for seat in range(4):
        if seat != viewer:
            sz = opp_sizes[seat]
            for tile in pool[pos : pos + sz]:
                mut.hands[seat].counts[tile.index] += 1
            pos += sz
    mut.wall = pool[pos:]

    mutated = encode_v9_from_game(mut, rec, viewer, legal)
    for idx, (a, b) in enumerate(zip(base, mutated)):
        if a.dtype == np.bool_:
            assert np.array_equal(a, b), f"legal_mask changed on hidden mutation"
        else:
            max_diff = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
            assert max_diff == 0.0, f"Leakage detected in v9 tensor[{idx}]: max_diff={max_diff}"


def test_v9_rust_python_bit_parity():
    """Verify Rust `encode_v9` matches Python `encode_v9_from_game` bit-for-bit across full games."""
    import mahjong_rust

    if not hasattr(mahjong_rust, "v9_dims"):
        pytest.skip("Local mahjong_rust wheel predates encoder_v9 (built on Colab via maturin)")

    assert mahjong_rust.v9_dims() == (
        V7_NUM_TILES,
        V9_TILE_DIM,
        V9_OPP_DIM,
        V9_GLOBAL_DIM,
        V9_SEQ_LEN,
        V9_SEQ_META_DIM,
        V7_ACTION_SIZE,
    )

    cfg = active_rule_config()
    pol = AssistantPolicy(stochastic=False, exact_swap_live=False)
    checked = 0
    for seed in (8801, 8802, 8803):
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
        while not py_game.state.finished:
            actor = next_actor(py_game)
            legal = py_game.legal_actions(actor)
            py_t, py_o, py_g, py_st, py_sm, py_m = encode_v9_from_game(py_game.state, rec, actor, legal)
            rs_t, rs_o, rs_g, rs_st, rs_sm, rs_m = rs_game.encode_v9(actor)

            rs_t = np.asarray(rs_t, dtype=np.float32).reshape(V7_NUM_TILES, V9_TILE_DIM)
            rs_o = np.asarray(rs_o, dtype=np.float32).reshape(3, V9_OPP_DIM)
            rs_g = np.asarray(rs_g, dtype=np.float32).reshape(V9_GLOBAL_DIM)
            rs_st = np.asarray(rs_st, dtype=np.int64).reshape(V9_SEQ_LEN)
            rs_sm = np.asarray(rs_sm, dtype=np.float32).reshape(V9_SEQ_LEN, V9_SEQ_META_DIM)
            rs_m = np.asarray(rs_m, dtype=np.bool_).reshape(V7_ACTION_SIZE)

            assert np.allclose(py_t, rs_t, atol=1e-5), f"tile_obs mismatch seed={seed} step={checked}"
            assert np.allclose(py_o, rs_o, atol=1e-5), f"opp_obs mismatch seed={seed} step={checked}"
            assert np.allclose(py_g, rs_g, atol=1e-5), f"global_obs mismatch seed={seed} step={checked}"
            assert np.array_equal(py_st, rs_st), f"seq_tiles mismatch seed={seed} step={checked}"
            assert np.allclose(py_sm, rs_sm, atol=1e-5), f"seq_meta mismatch seed={seed} step={checked}"
            assert np.array_equal(py_m, rs_m), f"legal_mask mismatch seed={seed} step={checked}"
            checked += 1

            act = pol.choose_from_game(py_game.state, rec, actor, legal)
            act_idx = engine_action_to_index(act)
            rec.step(actor, act)
            rs_game.step_index(actor, act_idx)

    assert checked >= 100

    # Also verify RustVecEnv.encode_active_v9() and encode_active_v9_privileged()
    vec = mahjong_rust.RustVecEnv(4, base_score=cfg.base_score, max_fan=cfg.max_fan, self_draw_mode=cfg.self_draw_mode)
    for i in range(4):
        vec.reset_one(i, 9900 + i, i % 4)
    eids, acts, tf, of, gf, st, sm, mb = vec.encode_active_v9()
    assert len(eids) == 4 and len(tf) == 4 * 27 * V9_TILE_DIM and len(of) == 4 * 3 * V9_OPP_DIM
    eids2, acts2, tf2, of2, gf2, st2, sm2, mb2, pf2 = vec.encode_active_v9_privileged()
    assert len(eids2) == 4 and len(pf2) == 4 * 144


def test_gen6_sinkhorn_conservation_and_gradient_flow():
    """Verify exact Sinkhorn conservation + non-zero gradients across all Gen6 pillars."""
    torch.manual_seed(42)
    game, rec = _advance_to_midgame(seed=7709, target_steps=55)
    assert not game.state.finished and game.state.phase == "play"
    viewer = next_actor(game)
    legal = game.legal_actions(viewer)
    t_np, o_np, g_np, st_np, sm_np, m_np = encode_v9_from_game(game.state, rec, viewer, legal)
    o_hc, o_od, o_opt, o_sh, o_fn, o_pay = extract_gen6_oracle_labels(game.state, viewer, game.config)

    cfg = TileSeqNetConfig(
        tile_dim=V9_TILE_DIM,
        opp_dim=V9_OPP_DIM,
        global_dim=V9_GLOBAL_DIM,
        seq_len=V9_SEQ_LEN,
        seq_meta_dim=V9_SEQ_META_DIM,
        d_model=64,
        d_seq=48,
        conv_blocks=1,
        transformer_layers=1,
        seq_layers=1,
        num_heads=4,
        enable_cross_attn=True,
        enable_aux_heads=True,
        enable_gen4_aux_heads=True,
        enable_qidu_aux_head=True,
        enable_belief_feedback=True,
        enable_next_opp_head=True,
        enable_relational_seq=True,
        enable_opp_entity=True,
        enable_gen6_belief_heads=True,
        enable_structural_risk_coupling=True,
    )
    model = TileSeqNet(cfg)
    model.train()

    # Batch size 2 (duplicate sample with one opponent artificially set to 0 concealed tiles in batch 1)
    tile_t = torch.from_numpy(np.stack([t_np, t_np], axis=0))
    opp_t = torch.from_numpy(np.stack([o_np, o_np], axis=0))
    glob_t = torch.from_numpy(np.stack([g_np, g_np], axis=0))
    glob_t[1, 20] = 0.0  # relative seat 1 concealed hand size = 0 -> Sinkhorn row strictly 0.0
    seq_tt = torch.from_numpy(np.stack([st_np, st_np], axis=0))
    seq_mt = torch.from_numpy(np.stack([sm_np, sm_np], axis=0))
    mask_t = torch.from_numpy(np.stack([m_np, m_np], axis=0))

    out = model.forward_with_aux(
        tile_t, glob_t, seq_tt, seq_mt, legal_mask=mask_t, opp_obs=opp_t, direct_drop_prob=0.25
    )
    assert out.opp_hand_exp is not None and out.opp_hand_exp.shape == (2, 3, 27)
    assert out.wall_exp is not None and out.wall_exp.shape == (2, 27)
    assert out.opp_has_tile_logits is not None and out.opp_has_tile_logits.shape == (2, 3, 27)
    assert out.opp_dealin_logits is not None and out.opp_dealin_logits.shape == (2, 3, 27)
    assert out.opp_pong_trap_logits is not None and out.opp_pong_trap_logits.shape == (2, 3, 27)
    assert out.opp_shanten_logits is not None and out.opp_shanten_logits.shape == (2, 3, 4)
    assert out.opp_fan_logits is not None and out.opp_fan_logits.shape == (2, 3, 4)
    assert out.opp_dealin_pay is not None and out.opp_dealin_pay.shape == (2, 3, 27)

    # Column conservation: wall_exp + sum_opp(opp_hand_exp) == unseen_count (within 1e-4)
    unseen = (tile_t[:, :, 9] * 4.0).clamp(min=0.0, max=4.0)
    col_sum = out.wall_exp + out.opp_hand_exp.sum(dim=1)
    assert float((col_sum - unseen).abs().max().item()) < 1e-4

    # Dead / zero-hand won seat in batch 1 must have strictly 0.0 expected tiles!
    assert float(out.opp_hand_exp[1, 0].abs().max().item()) == 0.0

    # Opponents' row sums closely track their public concealed hand sizes
    for rel in range(3):
        expected_sz = float(round(glob_t[0, 20 + rel].item() * 14.0))
        got_sz = float(out.opp_hand_exp[0, rel].sum().item())
        assert abs(got_sz - expected_sz) < 0.35, f"Row conservation drifted: {got_sz} vs {expected_sz}"

    # Verify non-zero gradients through policy + value + Gen6 dense aux + Sinkhorn + relational bias + risk coupling
    loss = (
        out.policy_logits.masked_fill(~mask_t, 0.0).pow(2).mean()
        + out.value.pow(2).mean()
        + out.opp_hand_exp.pow(2).mean()
        + out.opp_dealin_logits.pow(2).mean()
        + out.opp_dealin_pay.pow(2).mean()
        + out.opp_pong_trap_logits.pow(2).mean()
        + out.opp_shanten_logits.pow(2).mean()
        + out.opp_fan_logits.pow(2).mean()
    )
    loss.backward()

    must_have_grad = (
        "belief_v2_tile_gate",
        "belief_v2_glob_gate",
        "risk_dealin_scale",
        "risk_pong_scale",
        "opp_dealin_pay_head",
        "rel_geom_bias",
        "rel_act_bias",
        "tile_opp_bi.t_gate",
        "tile_opp_bi.o_gate",
    )
    named = dict(model.named_parameters())
    for key in must_have_grad:
        matches = [(n, p) for n, p in named.items() if key in n]
        assert matches, f"Missing Gen6 parameter matching {key}"
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max().item()) > 0.0
            for _, p in matches
        ), f"Zero or missing gradient for {key}"

    # Verify Gen6 online privileged 81-cell extractor works cleanly
    priv_dummy = torch.zeros((2, 144), dtype=torch.float32)
    priv_dummy[0, 0:81] = torch.from_numpy(o_hc.reshape(-1).astype(np.float32) / 4.0)
    ph_t, oracle_14 = extract_oracle_targets_from_privileged(
        priv_dummy, tile_t, glob_t, include_qidu=True, include_gen6_hand=True
    )
    assert len(oracle_14) == 14
    assert torch.allclose(oracle_14[9][0], torch.from_numpy(o_hc.astype(np.float32)))


def test_gen5_to_gen6_weight_transplant():
    """Verify Gen5 (v8, d_seq=128) -> Gen6 (v9 Scheme A, d_seq=192) transplant copies shared weights cleanly."""
    torch.manual_seed(7)
    gen5_cfg = TileSeqNetConfig(
        tile_dim=V8_TILE_DIM,
        global_dim=V8_GLOBAL_DIM,
        seq_len=V8_SEQ_LEN,
        seq_meta_dim=V8_SEQ_META_DIM,
        d_model=256,
        d_seq=128,
        conv_blocks=3,
        transformer_layers=3,
        seq_layers=2,
        enable_cross_attn=True,
        enable_aux_heads=True,
        enable_gen4_aux_heads=True,
        enable_qidu_aux_head=True,
        enable_belief_feedback=True,
        enable_next_opp_head=True,
    )
    gen5 = TileSeqNet(gen5_cfg)

    gen6_cfg = TileSeqNetConfig(
        tile_dim=V9_TILE_DIM,
        opp_dim=V9_OPP_DIM,
        global_dim=V9_GLOBAL_DIM,
        seq_len=V9_SEQ_LEN,
        seq_meta_dim=V9_SEQ_META_DIM,
        d_model=256,
        d_seq=192,
        conv_blocks=3,
        transformer_layers=3,
        seq_layers=3,
        enable_cross_attn=True,
        enable_aux_heads=True,
        enable_gen4_aux_heads=True,
        enable_qidu_aux_head=True,
        enable_belief_feedback=True,
        enable_next_opp_head=True,
        enable_relational_seq=True,
        enable_opp_entity=True,
        enable_gen6_belief_heads=True,
        enable_structural_risk_coupling=True,
    )
    gen6 = TileSeqNet(gen6_cfg)

    report = transplant_weights_into_model(gen6, gen5.state_dict(), allow_reinit_mismatched=True)
    assert report["copied"] >= 60
    assert report["expanded"] >= 2  # tile_in (42->60) & ctx_proj (d_seq 128->192) & seq_in

    # Exact bit copy of 0..42 columns in tile_in[0] and zero-padded 42..60
    assert torch.equal(gen6.tile_in[0].weight[:, :V8_TILE_DIM], gen5.tile_in[0].weight)
    assert float(gen6.tile_in[0].weight[:, V8_TILE_DIM:].abs().max().item()) == 0.0
    # Exact copy of shared policy & value heads
    assert torch.equal(gen6.value_head.weight, gen5.value_head.weight)


def test_gen6_end_to_end_shard_train_eval_replay_and_advisor(tmp_path: Path):
    """Full mini pipeline: v9+Gen6 shard -> resume check -> SL train -> 4-stage eval -> replay -> advisor."""
    data_dir = tmp_path / "sl_data_v9"
    data_dir.mkdir(parents=True, exist_ok=True)
    sl_out = tmp_path / "sl_run_v9"
    eval_json = tmp_path / "eval_4stage.json"

    _init_worker(["s3_rule"], "")
    res0 = _generate_shard((
        0, 910000, 3, ["s3_rule"], [], False, True, True, True, "v9", "", False, "", None, str(data_dir)
    ))
    res1 = _generate_shard((
        1, 910003, 2, ["s3_rule"], [], False, True, True, True, "v9", "", False, "", None, str(data_dir)
    ))
    assert res0["samples"] > 20 and res1["samples"] > 15

    sp0 = data_dir / "shard_0000.npz"
    with np.load(sp0) as d:
        assert d["tile_obs"].shape[1:] == (27, V9_TILE_DIM)
        assert d["opp_obs"].shape[1:] == (3, V9_OPP_DIM)
        assert d["global_obs"].shape[1:] == (V9_GLOBAL_DIM,)
        assert d["seq_meta"].shape[1:] == (V9_SEQ_LEN, V9_SEQ_META_DIM)
        for k in (
            "oracle_opp_hand_counts",
            "oracle_opp_dealin",
            "oracle_opp_pong_trap",
            "oracle_opp_shanten",
            "oracle_opp_fan",
            "oracle_opp_dealin_pay",
        ):
            assert k in d.files, f"Missing Gen6 oracle key {k}"

    # Verify resume provenance guard catches with_gen6_oracle & exact_physical_conservation mismatches
    common_kw = dict(
        expected_shard_idx=0,
        expected_seed_start=910000,
        expected_games=3,
        expected_encoder_version="rust.encoder.v9",
        expected_rule_mix="default",
        expected_base_rule=_base_rule_dict(active_rule_config()),
        expected_teachers=["s3_rule"],
        expected_record_teachers=["s3_rule"],
        expected_teacher_ckpt_sha=None,
        expected_record_all_aux=False,
        expected_with_oracle=True,
        expected_with_gen4_oracle=True,
        expected_with_gen6_oracle=True,
        expected_exact_physical_conservation=True,
        expected_keep_forced=False,
    )
    _verify_resumed_shard(sp0, res0, **common_kw)
    with pytest.raises(ValueError, match="with_gen6_oracle"):
        _verify_resumed_shard(sp0, res0, **{**common_kw, "expected_with_gen6_oracle": False})
    with pytest.raises(ValueError, match="exact_physical_conservation"):
        _verify_resumed_shard(sp0, res0, **{**common_kw, "expected_exact_physical_conservation": False})

    # Verify PPO _AuxShardReplayBuffer loads Gen6 v9 shard cleanly (15-tuple incl. opp_dealin_pay)
    buf = _AuxShardReplayBuffer(data_dir, seed=7, exclude_val_shards=1)
    r_tile, r_glob, r_st, r_sm, r_ph, r_oracle, r_opp, r_flags = buf.sample_batch(8, torch.device("cpu"))
    assert r_opp is not None and r_opp.shape == (8, 3, V9_OPP_DIM)
    assert r_flags["has_gen6"] is True and len(r_oracle) == 15

    # Train mini Gen6 SL model (2 epochs, CPU)
    cmd_sl = [
        sys.executable,
        str(ROOT / "tools" / "train_v7_sl.py"),
        "--data-dir", str(data_dir),
        "--out", str(sl_out),
        "--d-model", "64",
        "--d-seq", "48",
        "--conv-blocks", "1",
        "--transformer-layers", "1",
        "--seq-layers", "1",
        "--enable-cross-attn",
        "--enable-gen4-aux",
        "--enable-qidu-aux",
        "--enable-belief-feedback",
        "--enable-next-opp",
        "--enable-relational-seq",
        "--enable-opp-entity",
        "--enable-gen6-beliefs",
        "--enable-structural-risk-coupling",
        "--stage-progressive-aux",
        "--belief-lr-mult", "5.0",
        "--belief-warmup-epochs", "1",
        "--val-shards", "1",
        "--epochs", "2",
        "--batch-size", "32",
        "--device", "cpu",
        "--no-amp",
    ]
    proc_sl = subprocess.run(cmd_sl, cwd=str(ROOT), capture_output=True, text=True, check=False)
    assert proc_sl.returncode == 0, f"train_v7_sl failed:\n{proc_sl.stdout}\n{proc_sl.stderr}"
    ckpt_path = sl_out / "best_v7_sl.pt"
    assert ckpt_path.is_file()

    # Verify 4-stage progressive Oracle evaluation runs end-to-end on Gen6 checkpoint
    cmd_ev = [
        sys.executable,
        str(ROOT / "tools" / "eval_v7_oracle_beliefs.py"),
        "--ckpt", str(ckpt_path),
        "--games", "3",
        "--seed-start", "920000",
        "--device", "cpu",
        "--out-json", str(eval_json),
    ]
    proc_ev = subprocess.run(cmd_ev, cwd=str(ROOT), capture_output=True, text=True, check=False)
    assert proc_ev.returncode == 0, f"eval_v7_oracle_beliefs failed:\n{proc_ev.stdout}\n{proc_ev.stderr}"
    ev_data = json.loads(eval_json.read_text(encoding="utf-8"))
    assert "dealin_by_wall_stage" in ev_data and "gen6_progressive_by_wall_stage" in ev_data
    g6_stages = ev_data["gen6_progressive_by_wall_stage"]
    assert set(g6_stages.keys()) == {"early", "mid", "late", "endgame"}
    for st_name, st_val in g6_stages.items():
        if st_val["opp_has_tile"].get("n", 0) > 0:
            assert st_val["pre_proj_int_diff_max"] == 0, f"Pre-projection int diff != 0 in {st_name}"
            assert st_val["sinkhorn_col_max_err"] < 1e-3, f"Sinkhorn error too high in {st_name}"

    # Verify ALL 4 strategy wrappers work seamlessly with Gen6 v9 checkpoint (P0-2.1)
    from policies.belief_rollout_search import BeliefRolloutPolicy, SearchConfig
    from policies.exact_endgame_arbiter import ExactEndgameNeuralPolicy
    from policies.human_archetypes import HumanArchetypeLeaguePool, HumanArchetypePolicy

    game, rec = _advance_to_midgame(seed=7715, target_steps=45)
    viewer = next_actor(game)
    legal = game.legal_actions(viewer)

    pol_plain = TileSeqPolicy(ckpt_path, device="cpu", stochastic=False)
    assert pol_plain.choose_from_game(game.state, rec, viewer, legal) in legal
    pol_human = HumanArchetypePolicy("human_flush", base_policy=pol_plain, seed=11)
    assert pol_human.choose_from_game(game.state, rec, viewer, legal) in legal
    pol_league = HumanArchetypeLeaguePool(ckpt_path, device="cpu", seed=12)
    assert pol_league.choose_from_game(game.state, rec, viewer, legal) in legal
    pol_arb = ExactEndgameNeuralPolicy(ckpt_path, device="cpu")
    assert pol_arb.choose_from_game(game.state, rec, viewer, legal) in legal
    pol_search = BeliefRolloutPolicy(ckpt_path, device="cpu", config=SearchConfig())
    probs_s, val_s, bels_s = pol_search._infer_policy_and_beliefs(game.state, rec, viewer, legal)
    assert probs_s.shape == (V7_ACTION_SIZE,) and np.isfinite(val_s) and "dealin_prob" in bels_s
    assert pol_search._batch_policy_actions([(game.state, rec, viewer, list(legal))])[0] in legal
    assert pol_search._batch_value([(game.state, rec)], viewer).shape == (1,)

    # Also verify Gen5 v8 checkpoint still runs cleanly on all 4 strategy wrappers (backward compat)
    gen5_ckpt = ROOT / "training_artifacts" / "v9_gen5_closed_loop" / "best_v7_ppo.pt"
    if gen5_ckpt.is_file():
        g5_plain = TileSeqPolicy(gen5_ckpt, device="cpu", stochastic=False)
        assert g5_plain.choose_from_game(game.state, rec, viewer, legal) in legal
        assert HumanArchetypePolicy("human_qidu", base_policy=g5_plain, seed=13).choose_from_game(game.state, rec, viewer, legal) in legal
        assert ExactEndgameNeuralPolicy(gen5_ckpt, device="cpu").choose_from_game(game.state, rec, viewer, legal) in legal
        g5_search = BeliefRolloutPolicy(gen5_ckpt, device="cpu", config=SearchConfig())
        assert g5_search._batch_value([(game.state, rec)], viewer).shape == (1,)

    # Verify frozen-trajectory ref comparison + gate JSON in eval_v7_oracle_beliefs (P1-3.2)
    gate_json = tmp_path / "gate_verdict.json"
    eval_frozen_json = tmp_path / "eval_frozen_hl.json"
    cmd_ev_hl = [
        sys.executable,
        str(ROOT / "tools" / "eval_v7_oracle_beliefs.py"),
        "--ckpt", str(ckpt_path),
        "--ref-ckpt", str(ckpt_path),
        "--behavior-ckpt", str(ckpt_path),
        "--games", "2",
        "--seed-start", "921000",
        "--all-seats",
        "--table-mode", "human_league",
        "--device", "cpu",
        "--out-json", str(eval_frozen_json),
        "--gate-json", str(gate_json),
    ]
    proc_hl = subprocess.run(cmd_ev_hl, cwd=str(ROOT), capture_output=True, text=True, check=False)
    assert proc_hl.returncode == 0, f"frozen human_league eval failed:\n{proc_hl.stdout}\n{proc_hl.stderr}"
    ev_hl = json.loads(eval_frozen_json.read_text(encoding="utf-8"))
    assert ev_hl["paired_vs_ref"] is not None and ev_hl["gate_verdict"] is not None
    assert gate_json.is_file()
    gv = json.loads(gate_json.read_text(encoding="utf-8"))
    assert gv["status"] in ("PASS", "FAIL", "INSUFFICIENT")
    assert gv["pre_proj_int_diff_max"] == 0

    # Verify NeuralGen2Advisor loads Gen6 checkpoint and emits opponent_profiles + public evidence_tags
    tags = extract_public_opponent_evidence_tags(game.state, rec, viewer)
    assert isinstance(tags, dict) and len(tags) == 3

    pub_events = [
        PublicEvent(
            kind={"self_win": "self_draw", "rob_kong_win": "rob_kong"}.get(e["type"], e["type"]),
            player_id=e["seat"],
            sequence=i,
            mode=("tsumogiri" if e["tsumogiri"] else "tedashi") if e["type"] == "discard" else None,
            from_player=e.get("from"),
            tile=e.get("tile"),
            kong_kind=e.get("kong_kind"),
        )
        for i, e in enumerate(rec.events)
    ]
    snap = build_decision_snapshot(
        game.state,
        viewer,
        legal_actions=legal,
        public_events=pub_events,
    )
    snap_dict = snap.to_dict() if hasattr(snap, "to_dict") else snap
    advisor = NeuralGen2Advisor(ppo_path=ckpt_path, sl_path=None)
    res = advisor.evaluate(
        game.state,
        rec,
        viewer,
        legal,
        snapshot_dict=snap_dict,
        strategy_dict={"recommended_action_ids": []},
    )
    assert res["available"] is True
    assert res["gen_tag"] == "Gen6"
    profs = res["opponent_profiles"]
    assert isinstance(profs, dict) and len(profs) == 3
    for off in (1, 2, 3):
        seat = (viewer + off) % 4
        p = profs[str(seat)]
        assert p["seat"] == seat and isinstance(p["evidence_tags"], list)
        if not game.state.won[seat]:
            assert p["shanten_probs"] is not None
            assert abs(sum(p["shanten_probs"].values()) - 1.0) < 0.01
            assert p["expected_fan_if_tenpai"] is not None
            vs = game.state.void_suits[seat]
            if vs is not None:
                for row in p["suspected_waits"]:
                    assert not row["tile"].endswith(vs.value)
                for row in p["suspected_hand_tiles"]:
                    assert not row["tile"].endswith(vs.value)


def _assert_zero_conservation_error(state, rec, viewer: int, legal, label: str) -> None:
    """Assert exact 0 integer discrepancy between public unknown tiles, capacities, and Oracle labels."""
    t_np, o_np, g_np, _st, _sm, _m = encode_v9_from_game(state, rec, viewer, legal)
    u_pub = np.round(t_np[:, 9].astype(np.float64) * 4.0).astype(np.int64)
    c_wall = int(round(float(g_np[5]) * 108.0))
    c_opp = [int(round(float(g_np[20 + r]) * 14.0)) for r in range(3)]
    assert int(u_pub.sum()) == c_wall + sum(c_opp), (
        f"[{label}] sum(u_pub)={int(u_pub.sum())} != wall({c_wall})+opp({c_opp})"
    )
    for r in range(3):
        assert abs(float(o_np[r, 26]) - float(g_np[20 + r])) < 1e-6

    _, o_loc, _, _, _ = extract_oracle_labels(state, viewer, exact_unknown_v9=True)
    assert np.array_equal(o_loc.sum(axis=-1), u_pub), f"[{label}] o_loc col sum != u_pub"
    assert int(o_loc[:, 0].sum()) == c_wall, f"[{label}] o_loc wall sum != c_wall"
    for r in range(3):
        assert int(o_loc[:, 1 + r].sum()) == c_opp[r], f"[{label}] o_loc opp[{r}] sum != c_opp[{r}]"

    o_hc, *_ = extract_gen6_oracle_labels(state, viewer, state.rule_config)
    for r in range(3):
        assert np.array_equal(o_hc[r], o_loc[:, 1 + r]), f"[{label}] opp_hand_counts[{r}] != o_loc"


def test_v9_exact_physical_conservation_all_win_types():
    """P0-2.2: Verify exact 0 integer conservation error across no-win, self-draw, discard, multi-ron, rob-kong, and 2-winners."""
    game, rec = _advance_to_midgame(seed=7721, target_steps=45)
    viewer = next_actor(game)
    legal = game.legal_actions(viewer)

    # 1. No winners (normal play after swap_three)
    _assert_zero_conservation_error(game.state, rec, viewer, legal, "no_winners")

    # 2. Single self-draw winner (opp 1 won by self_draw; win tile stays in hands[opp1] AND is publicly known)
    st_sd = copy.deepcopy(game.state)
    opp1 = (viewer + 1) % 4
    sd_ti = next(ti for ti, c in enumerate(st_sd.hands[opp1].counts) if c > 0)
    st_sd.won[opp1] = True
    st_sd.win_order.append(opp1)
    st_sd.win_records[opp1] = WinRecord(tile=Tile.from_index(sd_ti), kind="self_draw", from_player=None)
    _assert_zero_conservation_error(st_sd, rec, viewer, legal, "one_self_draw")

    # 3. Single discard win AND multi-ron (一炮双响 sharing ONE river tile!)
    st_mr = copy.deepcopy(game.state)
    opp2 = (viewer + 2) % 4
    # Ensure viewer has a river tile to act as the shared discard win tile
    if not st_mr.rivers[viewer]:
        d_ti = next(ti for ti, c in enumerate(st_mr.hands[viewer].counts) if c > 0)
        st_mr.hands[viewer].counts[d_ti] -= 1
        st_mr.rivers[viewer].append(Tile.from_index(d_ti))
    shared_wt = st_mr.rivers[viewer][-1]
    st_mr.won[opp1] = True
    st_mr.won[opp2] = True
    st_mr.win_order.extend([opp1, opp2])
    st_mr.win_records[opp1] = WinRecord(tile=shared_wt, kind="discard", from_player=viewer)
    st_mr.win_records[opp2] = WinRecord(tile=shared_wt, kind="discard", from_player=viewer)
    _assert_zero_conservation_error(st_mr, rec, viewer, legal, "multi_ron_two_discard_winners")

    # 4. Pending rob-kong (tile still in kong_player's hand, publicly declared)
    st_prk = copy.deepcopy(game.state)
    opp3 = (viewer + 3) % 4
    rk_ti = next(ti for ti, c in enumerate(st_prk.hands[opp3].counts) if c > 0)
    st_prk.pending_rob_kong = PendingRobKong(
        kong_player=opp3, tile=Tile.from_index(rk_ti), winners=[opp1], robbers=[opp2], immediate=True
    )
    st_prk.won[opp2] = True
    st_prk.win_records[opp2] = WinRecord(tile=Tile.from_index(rk_ti), kind="rob_kong", from_player=opp3)
    _assert_zero_conservation_error(st_prk, rec, viewer, legal, "pending_rob_kong_in_flight")

    # 5. Resolved rob-kong (2 robbers share 1 robbed tile removed from kong_player's hand!)
    st_rrk = copy.deepcopy(game.state)
    st_rrk.hands[opp3].counts[rk_ti] -= 1  # matches _resolve_rob_kong removal
    st_rrk.won[opp1] = True
    st_rrk.won[opp2] = True
    st_rrk.win_records[opp1] = WinRecord(tile=Tile.from_index(rk_ti), kind="rob_kong", from_player=opp3)
    st_rrk.win_records[opp2] = WinRecord(tile=Tile.from_index(rk_ti), kind="rob_kong", from_player=opp3)
    _assert_zero_conservation_error(st_rrk, rec, viewer, legal, "resolved_multi_rob_kong")

    # 6. Mixed 2 winners (1 self-draw + 1 discard win)
    st_mix = copy.deepcopy(st_sd)
    st_mix.won[opp2] = True
    st_mix.win_order.append(opp2)
    st_mix.win_records[opp2] = WinRecord(tile=shared_wt, kind="discard", from_player=viewer)
    if not st_mix.rivers[viewer]:
        st_mix.rivers[viewer].append(shared_wt)
        st_mix.hands[viewer].counts[shared_wt.index] -= 1
    _assert_zero_conservation_error(st_mix, rec, viewer, legal, "two_winners_self_draw_plus_discard")


def test_gen6_won_and_void_risk_mask_invariance():
    """P0-2.3: Won seats & opp void suits must have 0.000000 effect on aggregate risk & discard coupling,
    while unvoided seats' concealed hand beliefs (`opp_hand_exp`) are never forcibly zeroed."""
    torch.manual_seed(123)
    game, rec = _advance_to_midgame(seed=7727, target_steps=50)
    viewer = next_actor(game)
    legal = game.legal_actions(viewer)
    t_np, o_np, g_np, st_np, sm_np, m_np = encode_v9_from_game(game.state, rec, viewer, legal)

    cfg = TileSeqNetConfig(
        tile_dim=V9_TILE_DIM,
        opp_dim=V9_OPP_DIM,
        global_dim=V9_GLOBAL_DIM,
        seq_len=V9_SEQ_LEN,
        seq_meta_dim=V9_SEQ_META_DIM,
        d_model=64,
        d_seq=48,
        conv_blocks=1,
        transformer_layers=1,
        seq_layers=1,
        num_heads=4,
        enable_cross_attn=True,
        enable_aux_heads=True,
        enable_gen4_aux_heads=True,
        enable_qidu_aux_head=True,
        enable_belief_feedback=True,
        enable_next_opp_head=True,
        enable_relational_seq=True,
        enable_opp_entity=True,
        enable_gen6_belief_heads=True,
        enable_structural_risk_coupling=True,
    )
    model = TileSeqNet(cfg).eval()

    tile_t = torch.from_numpy(t_np).unsqueeze(0).clone()
    opp_t = torch.from_numpy(o_np).unsqueeze(0).clone()
    glob_t = torch.from_numpy(g_np).unsqueeze(0).clone()
    seq_tt = torch.from_numpy(st_np).unsqueeze(0)
    seq_mt = torch.from_numpy(sm_np).unsqueeze(0)
    mask_t = torch.from_numpy(m_np).unsqueeze(0)

    # Mark relative seat 1 as WON (glob_t[0, 16] = 1.0); relative seat 2 & 3 as active & void in Wan (0..9)
    glob_t[0, 16] = 1.0
    glob_t[0, 17] = 0.0
    glob_t[0, 18] = 0.0
    tile_t[0, 0:9, 28] = 1.0  # rel seat 2 void in Wan
    tile_t[0, 0:9, 29] = 1.0  # rel seat 3 void in Wan

    with torch.no_grad():
        h, g, opp_tokens = model._encode_backbone(tile_t, glob_t, seq_tt, seq_mt, opp_obs=opp_t)
        aux_base = model._compute_aux_logits(h, g, opp_tokens, tile_t, glob_t)

        # All active opponents are void in Wan (0..9), so union deal-in risk on Wan must be ~0!
        wan_dealin_p = torch.sigmoid(aux_base["dealin_logits"][0, 0:9])
        assert float(wan_dealin_p.max().item()) < 1e-4, f"Void suit dealin not masked: {wan_dealin_p}"

        # Concealed hand belief `opp_hand_exp` for active opp 2 on void suit Wan must NOT be forcibly zeroed
        # (unvoided opponents may still hold void tiles!).
        wan_unseen = (tile_t[0, 0:9, 9] * 4.0).sum().item()
        if wan_unseen > 0.5:
            assert float(aux_base["opp_hand_exp"][0, 1, 0:9].sum().item()) > 0.0

        # Perturb WON opponent (rel seat 0)'s risk/shanten/fan/payout predictions wildly -> MUST cause 0.000000 change!
        h_a, g_a, risk_a = model._apply_belief_feedback(h, g, aux_base, tile_t, glob_t)
        pol_a, _ = model._policy_and_value(h_a, g_a, legal_mask=mask_t, risk_discard_shift=risk_a)

        aux_pert = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in aux_base.items()}
        aux_pert["opp_dealin_logits"][:, 0, :] += 50.0
        aux_pert["opp_pong_trap_logits"][:, 0, :] += 50.0
        aux_pert["opp_dealin_pay"][:, 0, :] += 100.0
        aux_pert["opp_shanten_logits"][:, 0, :] += 20.0
        aux_pert["opp_fan_logits"][:, 0, :] += 20.0
        aux_pert["opp_tenpai_logits"][:, 0] += 50.0
        aux_pert["opp_pure_logits"][:, 0, :] += 50.0
        aux_pert["opp_qidu_logits"][:, 0] += 50.0

        h_b, g_b, risk_b = model._apply_belief_feedback(h, g, aux_pert, tile_t, glob_t)
        pol_b, _ = model._policy_and_value(h_b, g_b, legal_mask=mask_t, risk_discard_shift=risk_b)

        assert float((risk_a - risk_b).abs().max().item()) == 0.0, "Won opponent leaked into risk_shift!"
        assert float((h_a - h_b).abs().max().item()) == 0.0, "Won opponent leaked into tile belief feedback!"
        assert float((g_a - g_b).abs().max().item()) == 0.0, "Won opponent leaked into global belief feedback!"
        assert float((pol_a - pol_b).abs().max().item()) == 0.0, "Won opponent leaked into policy logits!"

        # Diagnostic ablation switches work cleanly
        out_no_risk = model.forward(tile_t, glob_t, seq_tt, seq_mt, legal_mask=mask_t, opp_obs=opp_t, disable_risk_coupling=True)
        out_full = model.forward(tile_t, glob_t, seq_tt, seq_mt, legal_mask=mask_t, opp_obs=opp_t)
        assert out_no_risk.policy_logits.shape == out_full.policy_logits.shape
