"""Unit tests for Phase A continuous iteration engine (step-decayed paired GAE, cosine LR,
elite snapshot guard, two-stage promotion gate, registry upsert/seed rotation & loss diagnostics)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from tools.promote_v7_gen import (
    DEFAULT_REGISTRY,
    choose_fresh_seed_start,
    diagnose_arena_losses,
    evaluate_promotion_decision,
    load_registry,
    paired_margin_from_arena,
    save_registry,
    summarize_arena_policy,
    upsert_generation,
)
from tools.train_v7_ppo import (
    _compute_gae_for_trajectory,
    _compute_paired_gae,
    _scheduled_lr,
    _should_add_snapshot_to_pool,
)


def test_paired_gae_step_decay_and_raw_value_targets():
    vals = [0.05 * i for i in range(25)]
    adv_raw, ret_raw = _compute_gae_for_trajectory(vals, -0.8, gamma=0.995, gae_lambda=0.95)
    adv_pair, ret_pair = _compute_paired_gae(
        vals,
        raw_score=-8.0,
        opp_score=-10.0,
        gamma=0.995,
        gae_lambda=0.95,
        paired_adv_weight=0.45,
        paired_adv_decay=0.85,
    )
    # Value head targets must remain identical (calibrated to raw Mahjong points / 10)
    assert np.allclose(ret_pair, ret_raw)

    # Step 0 gets full w0=0.45 blend; step 24 gets near-zero paired weight (~0.009)
    diff_norm = 0.2
    assert math.isclose(float(adv_pair[0]), 0.55 * float(adv_raw[0]) + 0.45 * diff_norm, rel_tol=1e-5)
    w_last = 0.45 * (0.85**24)
    assert math.isclose(
        float(adv_pair[-1]), (1.0 - w_last) * float(adv_raw[-1]) + w_last * diff_norm, rel_tol=1e-5
    )
    # Effective paired weight decays ~50x from step 0 (0.45) to step 24 (~0.009)
    eff_w0 = abs(float(adv_pair[0] - adv_raw[0])) / abs(diff_norm - float(adv_raw[0]))
    eff_w_last = abs(float(adv_pair[-1] - adv_raw[-1])) / abs(diff_norm - float(adv_raw[-1]))
    assert math.isclose(eff_w0, 0.45, rel_tol=1e-4)
    assert math.isclose(eff_w_last, w_last, rel_tol=1e-4)
    assert eff_w0 > eff_w_last * 40.0

    # Flat decay=1.0 reproduces constant blend; weight=0 collapses identically to raw GAE
    adv_flat, _ = _compute_paired_gae(vals, -8.0, -10.0, 0.995, 0.95, paired_adv_weight=0.5, paired_adv_decay=1.0)
    assert np.allclose(adv_flat, 0.5 * adv_raw + 0.5 * diff_norm, atol=1e-6)
    adv_zero, _ = _compute_paired_gae(vals, -8.0, -10.0, 0.995, 0.95, paired_adv_weight=0.0)
    assert np.allclose(adv_zero, adv_raw)


def test_elite_snapshot_guard_blocks_unevaluated_snapshots():
    # When elite_only=False, always allow
    assert _should_add_snapshot_to_pool(False, None, 0.20, 0.15) is True
    # When elite_only=True, unevaluated snapshot (eval_m=None) must NEVER sneak into pool
    assert _should_add_snapshot_to_pool(True, None, 0.20, 0.15) is False
    # Weak evaluated snapshot blocked
    assert _should_add_snapshot_to_pool(True, {"score_vs_sl": 0.01}, 0.25, 0.15) is False
    # Strong evaluated snapshot allowed
    assert _should_add_snapshot_to_pool(True, {"score_vs_sl": 0.15}, 0.25, 0.15) is True


def test_cosine_lr_schedule_behavior():
    assert _scheduled_lr(1, 100, 10, 3e-5, 5e-6, "cosine") == 3e-5
    assert _scheduled_lr(10, 100, 10, 3e-5, 5e-6, "cosine") == 3e-5
    mid = _scheduled_lr(55, 100, 10, 3e-5, 5e-6, "cosine")
    assert math.isclose(mid, 0.5 * (3e-5 + 5e-6), rel_tol=1e-6)
    end = _scheduled_lr(100, 100, 10, 3e-5, 5e-6, "cosine")
    assert math.isclose(end, 5e-6, rel_tol=1e-6)
    assert _scheduled_lr(100, 100, 10, 3e-5, 5e-6, "constant") == 3e-5


def test_promotion_gate_splits_neural_significance_and_arena_guardrails():
    # Genuine +0.14 improvement in 4-way 1,200-deal arena (where CI95 ~ ±0.19) MUST PASS
    # once Tier 1 10,000-game neural gate proves significance (+0.20 ± 0.10)
    ok, reasons = evaluate_promotion_decision(
        neural_score=0.20,
        neural_ci95=0.10,
        arena_vs_champ={"deals": 1000, "diff": 0.14, "ci95": 0.19},
        arena_vs_assistant={"deals": 1000, "diff": 0.08, "ci95": 0.18},
        arena_vs_v9={"deals": 1000, "diff": 0.31, "ci95": 0.19},
        champ_vs_assistant={"deals": 1000, "diff": 0.00, "ci95": 0.18},
        champ_vs_v9={"deals": 1000, "diff": 0.27, "ci95": 0.19},
        cand_stats={"blowup_rate": 0.140},
        champ_stats={"blowup_rate": 0.138},
    )
    assert ok is True
    assert len(reasons) == 5

    # Fails if neural LCB <= 0
    ok_low, _ = evaluate_promotion_decision(neural_score=0.08, neural_ci95=0.11)
    assert ok_low is False

    # Fails if candidate regresses sharply against assistant_det (> 0.10 drop vs champion)
    ok_asst, r_asst = evaluate_promotion_decision(
        neural_score=0.22,
        neural_ci95=0.10,
        arena_vs_champ={"deals": 1000, "diff": 0.05, "ci95": 0.18},
        arena_vs_assistant={"deals": 1000, "diff": -0.15, "ci95": 0.18},
        champ_vs_assistant={"deals": 1000, "diff": 0.01, "ci95": 0.18},
    )
    assert ok_asst is False
    assert any("FAIL assistant_det guardrail" in r for r in r_asst)

    # Fails if defense blowup regresses by more than 1.0% even with higher score
    ok_def, reasons_def = evaluate_promotion_decision(
        neural_score=0.30,
        neural_ci95=0.10,
        cand_stats={"blowup_rate": 0.160},
        champ_stats={"blowup_rate": 0.138},
    )
    assert ok_def is False
    assert any("FAIL defense guardrail" in r for r in reasons_def)


def test_registry_upsert_and_fresh_seed_rotation():
    reg = {"schema_version": "v7_league_registry_v1", "current_champion": "gen1", "generations": []}
    upsert_generation(reg, "gen1", {"checkpoint": "gen1.pt", "arena_seed_start": 600_000, "promoted": True})
    # Tier 1 neural writes first
    upsert_generation(reg, "gen2", {"checkpoint": "gen2.pt", "neural_gate": {"score_vs_sl": 0.2, "ci95": 0.1}, "promoted": False})
    # Tier 2 arena merges into SAME gen2 entry without duplicating or wiping checkpoint
    upsert_generation(reg, "gen2", {"checkpoint": "", "arena_games": 4800, "arena_seed_start": 610_000, "promoted": True})

    assert len(reg["generations"]) == 2
    g2 = next(g for g in reg["generations"] if g["gen_id"] == "gen2")
    assert g2["checkpoint"] == "gen2.pt"
    assert g2["arena_games"] == 4800
    assert g2["neural_gate"]["score_vs_sl"] == 0.2
    assert g2["promoted"] is True

    # Auto seed rotation advances past 610_000 -> 620_000
    next_seed, reused = choose_fresh_seed_start(reg, None, gen_id="gen3", base=600_000, stride=10_000)
    assert next_seed == 620_000 and reused is False
    # Explicitly passing an earlier gen's seed triggers reuse warning
    old_seed, reused_old = choose_fresh_seed_start(reg, 600_000, gen_id="gen3", base=600_000, stride=10_000)
    assert old_seed == 600_000 and reused_old is True


def test_diagnose_exact_flush_dealin_vs_legacy_fallback():
    # Seat 0 dealt into seat 1 (non-flush), while seat 2 self-drew a flush:
    # With exact `dealt_in_to_flush=0`, seat 0 must be classified as `dealin_normal`, NOT `dealin_vs_flush`!
    exact_games = [
        {
            "seed": 1,
            "dealer": 0,
            "seats": [
                {"seat": 0, "policy": "v7_ppo", "score": -4.0, "won": False, "dealt_in": 1, "dealt_in_to_flush": 0, "flush": False, "blowup": False, "unready_end": False},
                {"seat": 1, "policy": "assistant_det", "score": 2.0, "won": True, "dealt_in": 0, "dealt_in_to_flush": 0, "flush": False, "blowup": False, "unready_end": False},
                {"seat": 2, "policy": "v9", "score": 6.0, "won": True, "dealt_in": 0, "dealt_in_to_flush": 0, "flush": True, "blowup": False, "unready_end": False},
                {"seat": 3, "policy": "v7_sl", "score": -4.0, "won": False, "dealt_in": 0, "dealt_in_to_flush": 0, "flush": False, "blowup": False, "unready_end": False},
            ],
        }
    ]
    diag = diagnose_arena_losses(exact_games, "v7_ppo")
    assert diag["exact_flush_dealin"] is True
    assert diag["loss_buckets"]["dealin_normal"]["count"] == 1
    assert diag["loss_buckets"]["dealin_vs_flush"]["count"] == 0


def test_registry_and_loss_diagnostics_on_verified_arena(tmp_path: Path):
    reg = load_registry(DEFAULT_REGISTRY)
    assert reg["current_champion"] == "gen1_v020_upd25"
    assert len(reg["generations"]) >= 2

    tmp_reg = tmp_path / "reg.json"
    save_registry(tmp_reg, reg)
    assert load_registry(tmp_reg)["current_champion"] == "gen1_v020_upd25"

    arena_path = Path("training_artifacts/v7_rust_run1/arena_v7_v020_500upd_1600g.json")
    if arena_path.is_file():
        games = json.loads(arena_path.read_text(encoding="utf-8"))["games"]
        st = summarize_arena_policy(games, "v7_ppo")
        assert st["n"] > 1000
        pm = paired_margin_from_arena(games, "v7_ppo", "v9_flush_push_cal_det")
        assert pm["deals"] > 200 and pm["diff"] > 0.0
        diag = diagnose_arena_losses(games, "v7_ppo", top_worst=5)
        assert diag["exact_flush_dealin"] is False
        assert diag["negative_seats"] > 0
        total_bucket_cnt = sum(b["count"] for b in diag["loss_buckets"].values())
        assert total_bucket_cnt == diag["negative_seats"]
        assert len(diag["worst_cases"]) == 5
