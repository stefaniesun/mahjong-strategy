"""Unit tests for Phase A continuous iteration engine (paired GAE, cosine LR, promotion gate & diagnostics)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from tools.promote_v7_gen import (
    DEFAULT_REGISTRY,
    diagnose_arena_losses,
    evaluate_promotion_decision,
    load_registry,
    paired_margin_from_arena,
    save_registry,
    summarize_arena_policy,
)
from tools.train_v7_ppo import _compute_gae_for_trajectory, _compute_paired_gae, _scheduled_lr


def test_paired_gae_preserves_raw_value_targets_and_cancels_deal_luck():
    vals = [0.1, 0.2, 0.3, 0.4]
    # Huge bad-luck deal (-8 pts) where opponent in the exact same seat lost even worse (-10 pts)
    adv_raw, ret_raw = _compute_gae_for_trajectory(vals, -0.8, gamma=0.995, gae_lambda=0.95)
    adv_pair, ret_pair = _compute_paired_gae(
        vals, raw_score=-8.0, opp_score=-10.0, gamma=0.995, gae_lambda=0.95, paired_adv_weight=0.5
    )
    # Value head targets must remain identical (calibrated to raw Mahjong points / 10)
    assert np.allclose(ret_pair, ret_raw)
    # Because learner outperformed opponent by +2.0 pts (+0.20 norm) on the same hand,
    # paired advantage must be strictly higher than raw advantage at every step
    expected = 0.5 * adv_raw + 0.5 * 0.2
    assert np.allclose(adv_pair, expected, atol=1e-6)
    assert float(adv_pair.mean()) > float(adv_raw.mean())

    # Weight=0 collapses identically to raw GAE
    adv_zero, _ = _compute_paired_gae(vals, -8.0, -10.0, 0.995, 0.95, paired_adv_weight=0.0)
    assert np.allclose(adv_zero, adv_raw)


def test_cosine_lr_schedule_behavior():
    # Constant during critic warmup
    assert _scheduled_lr(1, 100, 10, 3e-5, 5e-6, "cosine") == 3e-5
    assert _scheduled_lr(10, 100, 10, 3e-5, 5e-6, "cosine") == 3e-5
    # Midpoint of cosine decay
    mid = _scheduled_lr(55, 100, 10, 3e-5, 5e-6, "cosine")
    assert math.isclose(mid, 0.5 * (3e-5 + 5e-6), rel_tol=1e-6)
    # End of schedule hits min_lr
    end = _scheduled_lr(100, 100, 10, 3e-5, 5e-6, "cosine")
    assert math.isclose(end, 5e-6, rel_tol=1e-6)
    # Constant schedule never decays
    assert _scheduled_lr(100, 100, 10, 3e-5, 5e-6, "constant") == 3e-5


def test_promotion_gate_enforces_significance_and_defense_guardrail():
    ok, reasons = evaluate_promotion_decision(
        neural_score=0.22,
        neural_ci95=0.10,
        arena_vs_champ={"deals": 1000, "diff": 0.18, "ci95": 0.12},
        cand_stats={"blowup_rate": 0.140},
        champ_stats={"blowup_rate": 0.138},
    )
    assert ok is True
    assert len(reasons) == 3

    # Fails if neural LCB <= 0
    ok_low, _ = evaluate_promotion_decision(neural_score=0.08, neural_ci95=0.11)
    assert ok_low is False

    # Fails if defense blowup regresses by more than 1.0% even with higher score
    ok_def, reasons_def = evaluate_promotion_decision(
        neural_score=0.30,
        neural_ci95=0.10,
        cand_stats={"blowup_rate": 0.160},
        champ_stats={"blowup_rate": 0.138},
    )
    assert ok_def is False
    assert any("FAIL defense guardrail" in r for r in reasons_def)


def test_registry_and_loss_diagnostics_on_verified_arena(tmp_path: Path):
    # Registry loads cleanly
    reg = load_registry(DEFAULT_REGISTRY)
    assert reg["current_champion"] == "gen1_v020_upd25"
    assert len(reg["generations"]) >= 2

    tmp_reg = tmp_path / "reg.json"
    save_registry(tmp_reg, reg)
    assert load_registry(tmp_reg)["current_champion"] == "gen1_v020_upd25"

    # Diagnose on real verified 1,600-game arena JSON
    arena_path = Path("training_artifacts/v7_rust_run1/arena_v7_v020_500upd_1600g.json")
    if arena_path.is_file():
        games = json.loads(arena_path.read_text(encoding="utf-8"))["games"]
        st = summarize_arena_policy(games, "v7_ppo")
        assert st["n"] > 1000
        pm = paired_margin_from_arena(games, "v7_ppo", "v9_flush_push_cal_det")
        assert pm["deals"] > 200 and pm["diff"] > 0.0
        diag = diagnose_arena_losses(games, "v7_ppo", top_worst=5)
        assert diag["negative_seats"] > 0
        total_bucket_cnt = sum(b["count"] for b in diag["loss_buckets"].values())
        assert total_bucket_cnt == diag["negative_seats"]
        assert len(diag["worst_cases"]) == 5
