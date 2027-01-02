"""Regression tests for Phase A / A.1 flywheel:
- Step-decayed paired GAE & elite snapshot guard
- PPO eval-mode Dropout consistency (ratio == 1.0 before step 0 + live gradients)
- Fail-closed Tier 1 / Tier 2 promotion gates, SHA-256 provenance, concurrency & immutability
- Disjoint seed namespaces & partial interval overlap detection
- Exact settlement tenpai / chajiao / tax-refund attribution on review seeds 120000 & 120004
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from engine.config import active_rule_config
from learning.models.tile_seq_net import TileSeqNet, TileSeqNetConfig
from tools.promote_v7_gen import (
    ARENA_SEED_BASE,
    DEFAULT_REGISTRY,
    NEURAL_SEED_BASE,
    _cmd_arena,
    _rule_config_dict,
    choose_fresh_seed_start,
    diagnose_arena_losses,
    evaluate_promotion_decision,
    file_sha256,
    load_registry,
    paired_margin_from_arena,
    save_registry,
    summarize_arena_policy,
    upsert_generation,
    validate_arena_payload,
)
from tools.run_arena_tournament import _init_worker, _play_one_game
from tools.train_v7_ppo import (
    _compute_gae_for_trajectory,
    _compute_paired_gae,
    _scheduled_lr,
    _should_add_snapshot_to_pool,
)


def _make_synthetic_arena(
    *,
    deals: int,
    seed_start: int,
    cand_score: float = 0.25,
    champ_score: float = 0.05,
    asst_score: float = 0.05,
    v9_score: float = -0.35,
    cand_sha: str | None = None,
    champ_sha: str | None = None,
    finished: bool = True,
) -> dict:
    games = []
    policies = ["v7_ppo", "v7_sl", "assistant_det", "v9_flush_push_cal_det"]
    scores_map = {
        "v7_ppo": cand_score,
        "v7_sl": champ_score,
        "assistant_det": asst_score,
        "v9_flush_push_cal_det": v9_score,
    }
    for d in range(deals):
        seed = seed_start + d
        dealer = seed % 4
        for rot in range(4):
            lineup = policies[-rot:] + policies[:-rot] if rot else list(policies)
            seats = []
            for p, pol in enumerate(lineup):
                # Add slight deterministic deal jitter so SD > 0 across deals
                jitter = ((d % 5) - 2) * 0.05 if pol == "v7_ppo" else -((d % 5) - 2) * 0.05 if pol == "v9_flush_push_cal_det" else 0.0
                sc = round(scores_map[pol] + jitter, 4)
                seats.append(
                    {
                        "seat": p,
                        "policy": pol,
                        "score": sc,
                        "won": sc > 0,
                        "self_draw": False,
                        "dealt_in": 1 if sc < 0 else 0,
                        "dealt_in_to_flush": 0,
                        "kongs": 0,
                        "blowup": (d % 10 == 0 and pol in ("v7_ppo", "v7_sl")),
                        "big_win": False,
                        "unready_end": False,
                        "flush": False,
                    }
                )
            games.append(
                {
                    "deal_idx": d,
                    "rot": rot,
                    "seed": seed,
                    "dealer": dealer,
                    "lineup": lineup,
                    "finished": finished,
                    "steps": 40,
                    "seats": seats,
                }
            )
    payload = {
        "policies": policies,
        "deals": deals,
        "rotate": True,
        "seed_start": seed_start,
        "seed_min": seed_start,
        "seed_max": seed_start + deals - 1,
        "rule_config": _rule_config_dict(active_rule_config()),
        "games": games,
    }
    if cand_sha or champ_sha:
        payload["checkpoint_sha256"] = {}
        if cand_sha:
            payload["checkpoint_sha256"]["v7_ppo"] = cand_sha
        if champ_sha:
            payload["checkpoint_sha256"]["v7_sl"] = champ_sha
    return payload


def _arena_args(
    *,
    arena_json: Path,
    registry: Path,
    gen_id: str,
    candidate_ckpt: Path | None = None,
    champion_ckpt: Path | None = None,
    min_deals: int = 30,
    min_paired_deals: int = 20,
    require_arena_sig: bool = False,
    allow_arena_only: bool = False,
    trust_legacy_arena: bool = False,
    allow_reused_seeds: bool = False,
) -> argparse.Namespace:
    return argparse.Namespace(
        arena_json=arena_json,
        candidate_ckpt=candidate_ckpt,
        champion_ckpt=champion_ckpt,
        candidate_policy="v7_ppo",
        champion_policy="v7_sl",
        deals=40,
        min_deals=min_deals,
        min_paired_deals=min_paired_deals,
        require_full_rotation=False,
        seed_start=None,
        workers=1,
        min_diff=-0.02,
        require_arena_sig=require_arena_sig,
        max_anchor_regression=0.10,
        max_blowup_regression=0.010,
        allow_arena_only=allow_arena_only,
        trust_legacy_arena=trust_legacy_arena,
        allow_reused_seeds=allow_reused_seeds,
        out=None,
        gen_id=gen_id,
        registry=registry,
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
    assert np.allclose(ret_pair, ret_raw)

    diff_norm = 0.2
    assert math.isclose(float(adv_pair[0]), 0.55 * float(adv_raw[0]) + 0.45 * diff_norm, rel_tol=1e-5)
    w_last = 0.45 * (0.85**24)
    assert math.isclose(
        float(adv_pair[-1]), (1.0 - w_last) * float(adv_raw[-1]) + w_last * diff_norm, rel_tol=1e-5
    )
    eff_w0 = abs(float(adv_pair[0] - adv_raw[0])) / abs(diff_norm - float(adv_raw[0]))
    eff_w_last = abs(float(adv_pair[-1] - adv_raw[-1])) / abs(diff_norm - float(adv_raw[-1]))
    assert math.isclose(eff_w0, 0.45, rel_tol=1e-4)
    assert math.isclose(eff_w_last, w_last, rel_tol=1e-4)
    assert eff_w0 > eff_w_last * 40.0

    adv_flat, _ = _compute_paired_gae(vals, -8.0, -10.0, 0.995, 0.95, paired_adv_weight=0.5, paired_adv_decay=1.0)
    assert np.allclose(adv_flat, 0.5 * adv_raw + 0.5 * diff_norm, atol=1e-6)
    adv_zero, _ = _compute_paired_gae(vals, -8.0, -10.0, 0.995, 0.95, paired_adv_weight=0.0)
    assert np.allclose(adv_zero, adv_raw)


def test_elite_snapshot_guard_blocks_unevaluated_snapshots():
    assert _should_add_snapshot_to_pool(False, None, 0.20, 0.15) is True
    assert _should_add_snapshot_to_pool(True, None, 0.20, 0.15) is False
    assert _should_add_snapshot_to_pool(True, {"score_vs_sl": 0.01}, 0.25, 0.15) is False
    assert _should_add_snapshot_to_pool(True, {"score_vs_sl": 0.15}, 0.25, 0.15) is True


def test_cosine_lr_schedule_behavior():
    assert _scheduled_lr(1, 100, 10, 3e-5, 5e-6, "cosine") == 3e-5
    assert _scheduled_lr(10, 100, 10, 3e-5, 5e-6, "cosine") == 3e-5
    mid = _scheduled_lr(55, 100, 10, 3e-5, 5e-6, "cosine")
    assert math.isclose(mid, 0.5 * (3e-5 + 5e-6), rel_tol=1e-6)
    end = _scheduled_lr(100, 100, 10, 3e-5, 5e-6, "cosine")
    assert math.isclose(end, 5e-6, rel_tol=1e-6)
    assert _scheduled_lr(100, 100, 10, 3e-5, 5e-6, "constant") == 3e-5


def test_ppo_eval_mode_disables_dropout_with_exact_ratio_one_and_live_gradients():
    torch.manual_seed(42)
    cfg = TileSeqNetConfig(d_model=64, d_seq=32, conv_blocks=1, transformer_layers=1, seq_layers=1, num_heads=4, seq_heads=2, dropout=0.1)
    model = TileSeqNet(cfg)

    bsz = 16
    tile = torch.randn(bsz, 27, 42)
    glob = torch.randn(bsz, 48)
    seq_t = torch.randint(0, 28, (bsz, 72))
    seq_m = torch.randn(bsz, 72, 7)
    mask = torch.zeros(bsz, 637, dtype=torch.bool)
    mask[:, :8] = True
    acts = torch.randint(0, 8, (bsz,))

    # Rollout sampling in eval()
    model.eval()
    with torch.no_grad():
        old_logits = model(tile, glob, seq_t, seq_m, legal_mask=mask).policy_logits
        old_logp = F.log_softmax(old_logits, dim=-1).gather(1, acts.unsqueeze(-1)).squeeze(-1)

    # PPO update in eval() (Dropout OFF, autograd ON): ratio must be exact 1.0000 and gradients must flow
    model.eval()
    out_eval = model(tile, glob, seq_t, seq_m, legal_mask=mask)
    new_logp = F.log_softmax(out_eval.policy_logits, dim=-1).gather(1, acts.unsqueeze(-1)).squeeze(-1)
    ratio_eval = (new_logp - old_logp).exp()
    assert torch.allclose(ratio_eval, torch.ones_like(ratio_eval), atol=1e-6)

    loss = -new_logp.mean() + out_eval.value.pow(2).mean()
    loss.backward()
    grad_norm = sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0


def test_promotion_gate_fail_closed_and_preserves_tier1_failure():
    # Fail-closed when no evidence is provided
    ok_empty, _ = evaluate_promotion_decision()
    assert ok_empty is False

    # Preserves Tier 1 failure even when score - ci95 > 0 under default min_neural_lcb=0.0
    ok_t1_fail, reasons_t1 = evaluate_promotion_decision(
        neural_score=0.20,
        neural_ci95=0.10,
        neural_passed=False,
        arena_vs_champ={"deals": 1000, "diff": 0.14, "ci95": 0.19},
    )
    assert ok_t1_fail is False
    assert any("preserved Tier 1 verdict" in r for r in reasons_t1)

    # Rejects arena_vs_champ with insufficient paired deals (e.g. 0 or 1)
    ok_zero_deals, _ = evaluate_promotion_decision(
        neural_score=0.25,
        neural_ci95=0.10,
        neural_passed=True,
        arena_vs_champ={"deals": 0, "diff": 0.0, "ci95": 0.0},
    )
    assert ok_zero_deals is False

    # Genuine +0.14 improvement passes when Tier 1 proved significance
    ok, reasons = evaluate_promotion_decision(
        neural_score=0.20,
        neural_ci95=0.10,
        neural_passed=True,
        neural_deals=2500,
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


def test_cmd_arena_rejects_all_review_p0_counterexamples_on_disk(tmp_path: Path):
    ckpt_a = tmp_path / "cand_A.pt"
    ckpt_b = tmp_path / "cand_B.pt"
    ckpt_champ = tmp_path / "champ_gen1.pt"
    ckpt_a.write_bytes(b"weights-candidate-A")
    ckpt_b.write_bytes(b"weights-candidate-B")
    ckpt_champ.write_bytes(b"weights-champion-gen1")
    sha_a = file_sha256(ckpt_a)
    sha_b = file_sha256(ckpt_b)
    sha_champ = file_sha256(ckpt_champ)

    def _fresh_reg(
        name: str,
        *,
        neural_passed: bool = True,
        neural_min_lcb: float = 0.0,
        current_champ: str = "gen1_base",
    ) -> Path:
        p = tmp_path / f"{name}.json"
        save_registry(
            p,
            {
                "schema_version": "v7_league_registry_v1",
                "current_champion": current_champ,
                "generations": [
                    {
                        "gen_id": "gen1_base",
                        "checkpoint": str(ckpt_champ),
                        "candidate_sha256": sha_champ,
                        "arena_seed_start": 600_000,
                        "arena_seed_range": [600_000, 601_199],
                        "promoted": True,
                    },
                    {
                        "gen_id": "trial",
                        "checkpoint": str(ckpt_a),
                        "candidate_sha256": sha_a,
                        "parent_champion_id": "gen1_base",
                        "champion_sha256": sha_champ,
                        "rule_config": _rule_config_dict(active_rule_config()),
                        "neural_seed_start": NEURAL_SEED_BASE,
                        "neural_seed_range": [NEURAL_SEED_BASE, NEURAL_SEED_BASE + 2499],
                        "neural_min_lcb": neural_min_lcb,
                        "neural_gate": {"deals": 2500, "games": 10000, "score_vs_sl": 0.20, "ci95": 0.10},
                        "neural_passed": neural_passed,
                        "promoted": False,
                    },
                ],
            },
        )
        return p

    # Case A: Empty {"games": []} MUST be rejected
    empty_arena = tmp_path / "empty.json"
    empty_arena.write_text(json.dumps({"games": []}), encoding="utf-8")
    reg_a = _fresh_reg("reg_empty")
    _cmd_arena(_arena_args(arena_json=empty_arena, registry=reg_a, gen_id="trial", candidate_ckpt=ckpt_a))
    assert load_registry(reg_a)["current_champion"] == "gen1_base"

    # Case B: Single unfinished game (finished=false, +1 vs -1) with strict sig MUST be rejected
    unfin_arena = tmp_path / "unfin.json"
    unfin_arena.write_text(
        json.dumps(_make_synthetic_arena(deals=1, seed_start=4_000_000, cand_score=1.0, champ_score=-1.0, cand_sha=sha_a, champ_sha=sha_champ, finished=False)),
        encoding="utf-8",
    )
    reg_b = _fresh_reg("reg_unfin")
    _cmd_arena(
        _arena_args(
            arena_json=unfin_arena,
            registry=reg_b,
            gen_id="trial",
            candidate_ckpt=ckpt_a,
            champion_ckpt=ckpt_champ,
            require_arena_sig=True,
        )
    )
    assert load_registry(reg_b)["current_champion"] == "gen1_base"

    # Case C: Tier 1 failed under custom --min-lcb 0.15 (LCB=0.10) MUST stay rejected
    good_arena = tmp_path / "good_arena.json"
    good_arena.write_text(
        json.dumps(_make_synthetic_arena(deals=40, seed_start=4_000_000, cand_sha=sha_a, champ_sha=sha_champ)),
        encoding="utf-8",
    )
    reg_c = _fresh_reg("reg_t1fail", neural_passed=False, neural_min_lcb=0.15)
    _cmd_arena(
        _arena_args(
            arena_json=good_arena,
            registry=reg_c,
            gen_id="trial",
            candidate_ckpt=ckpt_a,
            champion_ckpt=ckpt_champ,
        )
    )
    assert load_registry(reg_c)["current_champion"] == "gen1_base"

    # Case D: Weight mismatch (Tier 1 = A, Tier 2 CLI = B) MUST be rejected
    reg_d = _fresh_reg("reg_mismatch")
    _cmd_arena(
        _arena_args(
            arena_json=good_arena,
            registry=reg_d,
            gen_id="trial",
            candidate_ckpt=ckpt_b,
            champion_ckpt=ckpt_champ,
        )
    )
    assert load_registry(reg_d)["current_champion"] == "gen1_base"

    # Case E: Imported legacy arena (seed_start=120000, no checkpoint_sha256) MUST record real seed 120000 and reject promotion
    legacy_arena = tmp_path / "legacy_120k.json"
    legacy_arena.write_text(json.dumps(_make_synthetic_arena(deals=40, seed_start=120_000)), encoding="utf-8")
    reg_e = _fresh_reg("reg_legacy")
    _cmd_arena(_arena_args(arena_json=legacy_arena, registry=reg_e, gen_id="trial"))
    reg_e_after = load_registry(reg_e)
    assert reg_e_after["current_champion"] == "gen1_base"
    trial_e = next(g for g in reg_e_after["generations"] if g["gen_id"] == "trial")
    assert trial_e["arena_seed_start"] == 120_000
    assert trial_e["arena_seed_range"] == [120_000, 120_039]

    # Case F: Full valid promotion succeeds on disk AND updates current_champion
    reg_f = _fresh_reg("reg_valid")
    _cmd_arena(
        _arena_args(
            arena_json=good_arena,
            registry=reg_f,
            gen_id="trial",
            candidate_ckpt=ckpt_a,
            champion_ckpt=ckpt_champ,
        )
    )
    reg_f_after = load_registry(reg_f)
    assert reg_f_after["current_champion"] == "trial"
    trial_f = next(g for g in reg_f_after["generations"] if g["gen_id"] == "trial")
    assert trial_f["promoted"] is True
    assert trial_f["candidate_sha256"] == sha_a

    # Case G: Trying to overwrite already-promoted `trial` with different weights B MUST be rejected without mutating disk record
    bad_b_arena = tmp_path / "arena_b.json"
    bad_b_arena.write_text(
        json.dumps(_make_synthetic_arena(deals=40, seed_start=4_100_000, cand_sha=sha_b, champ_sha=sha_champ)),
        encoding="utf-8",
    )
    _cmd_arena(
        _arena_args(
            arena_json=bad_b_arena,
            registry=reg_f,
            gen_id="trial",
            candidate_ckpt=ckpt_b,
            champion_ckpt=ckpt_champ,
        )
    )
    reg_f_recheck = load_registry(reg_f)
    trial_recheck = next(g for g in reg_f_recheck["generations"] if g["gen_id"] == "trial")
    assert trial_recheck["candidate_sha256"] == sha_a
    assert trial_recheck["checkpoint"] == str(ckpt_a)

    # Case H: Concurrent promotion changed current_champion from gen1_base -> gen1_rival before trial finished
    reg_h = _fresh_reg("reg_concurrent", current_champ="gen1_rival")
    _cmd_arena(
        _arena_args(
            arena_json=good_arena,
            registry=reg_h,
            gen_id="trial",
            candidate_ckpt=ckpt_a,
            champion_ckpt=ckpt_champ,
        )
    )
    assert load_registry(reg_h)["current_champion"] == "gen1_rival"


@pytest.fixture
def promotion(tmp_path):
    a, b, c = [tmp_path / f"{name}.pt" for name in "ABC"]
    for path in (a, b, c):
        path.write_bytes(path.name.encode())
    args = _arena_args(arena_json=tmp_path / "arena.json", registry=tmp_path / "reg.json",
                       gen_id="trial", candidate_ckpt=a, champion_ckpt=c)
    save_registry(args.registry, {
        "current_champion": "base",
        "generations": [
            dict(gen_id="base", checkpoint=str(c), candidate_sha256=file_sha256(c), promoted=True),
            dict(gen_id="trial", checkpoint=str(a), candidate_sha256=file_sha256(a),
                 parent_champion_id="base", champion_sha256=file_sha256(c),
                 rule_config=_rule_config_dict(active_rule_config()), neural_passed=True,
                 neural_gate=dict(deals=2500, games=10000, score_vs_sl=0.20, ci95=0.10), promoted=False),
        ],
    })
    data = _make_synthetic_arena(deals=args.deals, seed_start=ARENA_SEED_BASE,
                                 cand_sha=file_sha256(a), champ_sha=file_sha256(c))
    return args, data, b


def test_rejected_arena_cannot_rebind_tier1_on_retry(promotion):
    args, data, b = promotion
    original = load_registry(args.registry)["generations"][1]
    data["checkpoint_sha256"]["v7_ppo"] = file_sha256(b)
    args.candidate_ckpt = b
    args.arena_json.write_text(json.dumps(data))
    for _ in range(2):
        _cmd_arena(args)
    reg = load_registry(args.registry)
    assert reg["current_champion"] == "base"
    for key in original:
        assert reg["generations"][1][key] == original[key]
    assert len(reg["generations"][1]["arena_failures"]) == 2


def test_neural_checks_champion_before_simulation_and_rechecks_seed_on_commit(promotion, monkeypatch):
    from policies import tile_seq_policy
    from tools import promote_v7_gen, train_v7_ppo

    args, _, b = promotion
    argv = ["promote", "neural", "--candidate", str(args.candidate_ckpt), "--registry", str(args.registry),
            "--gen-id", "new", "--device", "cpu", "--champion"]
    reg = load_registry(args.registry)
    monkeypatch.setattr(tile_seq_policy, "load_tile_seq_model", lambda *args: (None, {}))

    def simulate(**kwargs):
        concurrent = load_registry(args.registry)
        concurrent["generations"].append(dict(gen_id="rival", neural_seed_range=[3_000_010, 3_002_509]))
        save_registry(args.registry, concurrent)
        return dict(deals=2500, games=10000, score_vs_sl=0.20, ci95=0.10, elapsed_sec=1)

    monkeypatch.setattr(train_v7_ppo, "_evaluate_paired_vs_anchor", simulate)
    monkeypatch.setattr(sys, "argv", argv + [str(b)])
    with pytest.raises(ValueError, match="registered champion"):
        promote_v7_gen.main()
    assert load_registry(args.registry) == reg
    monkeypatch.setattr(sys, "argv", argv + [str(args.champion_ckpt)])
    with pytest.raises(ValueError, match="concurrent"):
        promote_v7_gen.main()
    assert all(g["gen_id"] != "new" for g in load_registry(args.registry)["generations"])


def test_training_seed_budget_uses_resume_cursor_and_all_started_tables():
    from tools import train_v7_ppo

    args = argparse.Namespace(seed=10_000_000, eval_seed_start=2_000_000, eval_deals=250,
                              updates=10, games_per_update=512, learner_seats=2,
                              num_envs=256, paired_rollout=False)
    # The last update starts 256 tables and resets another 511.
    with pytest.raises(ValueError, match="overlap"):
        train_v7_ppo._training_seed_range(args, start_update=10, seed_cursor=1_999_400)
    args.paired_rollout = True
    assert train_v7_ppo._training_seed_range(args, start_update=10, seed_cursor=1_999_400) == (1_999_400, 1_999_655)


def test_history_of_failed_attempts_is_not_lost_on_retry(promotion):
    args, data, _ = promotion
    for start in [ARENA_SEED_BASE, ARENA_SEED_BASE + 100_000]:
        failed = _make_synthetic_arena(deals=args.deals, seed_start=start, cand_score=-1,
                                        cand_sha=file_sha256(args.candidate_ckpt),
                                        champ_sha=file_sha256(args.champion_ckpt))
        args.arena_json.write_text(json.dumps(failed))
        _cmd_arena(args)
    reg = load_registry(args.registry)
    assert choose_fresh_seed_start(reg, ARENA_SEED_BASE, gen_id="next")[1] is True


@pytest.mark.parametrize("case", [
    "wrong_parent", "missing_champ_hash", "missing_candidate_hash", "stale_candidate",
    "short_plan", "single_rotation", "rotation_disabled", "wrong_rot", "wrong_dealer",
    "single_seed", "missing_finished", "no_anchors", "sparse_anchors", "bad_seed_start",
    "incomplete_neural",
])
def test_formal_promotion_requires_complete_bound_evidence(promotion, case):
    args, data, b = promotion
    reg = load_registry(args.registry)
    trial = reg["generations"][1]
    games = data["games"]
    if case == "wrong_parent":
        args.champion_ckpt = b
        data["checkpoint_sha256"]["v7_sl"] = trial["champion_sha256"] = file_sha256(b)
    elif case == "missing_champ_hash":
        del data["checkpoint_sha256"]["v7_sl"]
    elif case == "missing_candidate_hash":
        del data["checkpoint_sha256"]["v7_ppo"]
    elif case == "stale_candidate":
        args.candidate_ckpt.write_bytes(b"new weights")
        args.candidate_ckpt = None
    elif case == "short_plan":
        args.deals = 1200
    elif case in ("single_rotation", "rotation_disabled"):
        data["games"] = games[::4]
        if case == "rotation_disabled":
            args.require_full_rotation = True
            data["rotate"] = False
    elif case == "wrong_rot":
        games[1]["rot"] = 0
    elif case == "wrong_dealer":
        games[1]["dealer"] = 1
    elif case == "single_seed":
        for g in games:
            g["seed"] = ARENA_SEED_BASE
    elif case == "missing_finished":
        del games[1]["finished"]
    elif case in ("no_anchors", "sparse_anchors"):
        for g in games[4 if case == "sparse_anchors" else 0:]:
            for s in g["seats"]:
                s["policy"] = {"assistant_det": "v7_ppo", "v9_flush_push_cal_det": "v7_sl"}.get(s["policy"], s["policy"])
            g["lineup"] = [s["policy"] for s in g["seats"]]
    elif case == "bad_seed_start":
        data["seed_start"] += 10
    elif case == "incomplete_neural":
        trial["neural_gate"]["games"] -= 1
    save_registry(args.registry, reg)
    args.arena_json.write_text(json.dumps(data))
    _cmd_arena(args)
    assert load_registry(args.registry)["current_champion"] == "base"


def test_arena_resume_binds_weights_and_schedule(tmp_path, monkeypatch):
    from tools import run_arena_tournament as tour

    out = tmp_path / "arena.json"
    weight = tmp_path / "model.pt"
    weight.write_bytes(b"A")
    argv = ["arena", "--policies", "v7_ppo,s3_rule,s3_plus,assistant_det", "--deals", "1",
            "--v7-ppo-checkpoint", str(weight), "--out", str(out), "--workers", "1"]
    # Only the expensive game simulation is replaced. Exercise actual checkpoint IO and resume.
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setattr(tour.concurrent.futures, "ProcessPoolExecutor",
                        lambda max_workers, **kw: ThreadPoolExecutor(max_workers=max_workers))
    def simulated_batch(args):
        batch, _ = args
        return [dict(seed=seed, deal_idx=d, dealer=dealer, rot=i, finished=True,
                     lineup=lineup[-i:] + lineup[:-i], seats=[dict(seat=p, policy=name, score=0,
                         won=False, self_draw=False, dealt_in=0, kongs=0, big_win=False, blowup=False)
                         for p, name in enumerate(lineup[-i:] + lineup[:-i])])
                for d, seed, dealer, lineup in batch for i in range(4)]
    monkeypatch.setattr(tour, "_worker_run_deal_batch", simulated_batch)
    monkeypatch.setattr(sys, "argv", argv)
    tour.main()
    monkeypatch.setattr(sys, "argv", argv + ["--resume"])
    tour.main()
    before = out.read_bytes()
    weight.write_bytes(b"B")
    with pytest.raises(SystemExit, match="resume"):
        tour.main()
    weight.write_bytes(b"A")
    monkeypatch.setattr(sys, "argv", argv + ["--resume", "--seed-start", "4900000"])
    with pytest.raises(SystemExit, match="resume"):
        tour.main()
    assert out.read_bytes() == before


def test_seed_interval_partial_overlap_and_disjoint_namespaces():
    reg = {
        "schema_version": "v7_league_registry_v1",
        "current_champion": "gen1",
        "generations": [
            {"gen_id": "gen1", "arena_seed_start": ARENA_SEED_BASE, "arena_seed_range": [ARENA_SEED_BASE, ARENA_SEED_BASE + 1199]},
        ],
    }
    # Auto rotation skips overlapping block cleanly
    next_seed, reused = choose_fresh_seed_start(reg, None, span=1200, gen_id="gen2", base=ARENA_SEED_BASE, stride=100_000)
    assert next_seed == ARENA_SEED_BASE + 100_000 and reused is False

    # Partial interval overlap (start differs, but [base+500..base+1699] intersects [base..base+1199]) MUST trigger overlap=True
    _, partial_overlap = choose_fresh_seed_start(
        reg, ARENA_SEED_BASE + 500, span=1200, gen_id="gen2", base=ARENA_SEED_BASE, stride=100_000
    )
    assert partial_overlap is True


def test_settlement_tenpai_not_misclassified_as_unready_on_review_seeds():
    # Exact counterexamples reproduced in docs/v7_iteration_flywheel_review.md Section 4:
    # 4 seats of RulePolicy (s3_rule), dealer = seed % 4, seeds 120000 (seat 3) & 120004 (seat 2).
    _init_worker(["s3_rule"], None, None, None, None, None, None)
    lineup = ["s3_rule", "s3_rule", "s3_rule", "s3_rule"]

    for seed, tenpai_seat in ((120_000, 3), (120_004, 2)):
        res = _play_one_game(seed, seed % 4, lineup, seed)
        assert res["finished"] is True
        target = res["seats"][tenpai_seat]
        assert target["is_ting_at_end"] is True
        assert target["unready_end"] is False

        # Exact zero-remainder accounting invariant across ALL 4 seats
        for s in res["seats"]:
            sb = s["score_breakdown"]
            reconstructed = sum(sb.values())
            assert math.isclose(reconstructed, s["score"], abs_tol=1e-3), (
                f"seed={seed} seat={s['seat']} breakdown={sb} sum={reconstructed} != score={s['score']}"
            )

    # Confirm diagnose_arena_losses uses exact score_breakdown without mislabeling tenpai seats as chajiao
    diag = diagnose_arena_losses(
        [_play_one_game(120_000, 0, lineup, 120_000), _play_one_game(120_004, 0, lineup, 120_004)],
        "s3_rule",
    )
    assert diag["exact_score_breakdown"] is True
    assert "event_breakdown_per_game" in diag


def test_registry_schema_and_verified_arena_diagnostics(tmp_path: Path):
    # Fixture-independent structural check (never hardcodes a specific champion name)
    reg = load_registry(DEFAULT_REGISTRY)
    assert reg.get("schema_version") == "v7_league_registry_v1"
    assert reg.get("current_champion") is not None
    gen_ids = {g["gen_id"] for g in reg.get("generations", [])}
    assert reg["current_champion"] in gen_ids

    tmp_reg = tmp_path / "reg.json"
    save_registry(tmp_reg, reg)
    assert load_registry(tmp_reg)["current_champion"] == reg["current_champion"]

    arena_path = Path("training_artifacts/v7_rust_run1/arena_v7_v020_500upd_1600g.json")
    if arena_path.is_file():
        data = json.loads(arena_path.read_text(encoding="utf-8"))
        comp = validate_arena_payload(data, candidate_policy="v7_ppo", champion_policy="v7_sl", min_deals=100, min_paired_deals=50)
        assert comp["ok"] is True
        games = data["games"]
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
