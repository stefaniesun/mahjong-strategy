"""Generational Promotion Gate, League Registry & Loss-Clustering Diagnostic for v7 TileSeqNet.

Provides a unified, monotonic promotion discipline for continuous RL iteration:
1. `neural`: Fast RustVecEnv 4-seat rotated paired duel (`--deals 2500` = 10,000 games in ~1-2 min on GPU,
   CI95 ~ ±0.11) comparing candidate vs current champion (and optional SL anchor).
2. `arena`:  Cross-engine 4,800-game (`--deals 1200`, fixed seed `600000`) audit against live rule anchors
   (`assistant_det`, `v9_flush_push_cal_det`, and previous champion) via `tools/run_arena_tournament.py`
   or by analyzing an already-generated arena JSON.
3. `diagnose`: Breaks down a policy's losses and blowups from any arena JSON into actionable buckets
   (deal-in, opponent flush blowups, unready-end chajiao, slow non-win hands) + worst seeds for replay.
4. `registry`: Maintains `training_artifacts/v7_league/registry.json` tracking every generation's
   checkpoints, lineage, neural/arena scores, and monotonic champion promotions.

Usage examples:
    # Fast 10,000-game neural promotion gate on Colab GPU
    python tools/promote_v7_gen.py neural \\
        --candidate /content/drive/.../gen2/best_v7_ppo.pt \\
        --champion  /content/drive/.../gen1/best_v7_ppo.pt \\
        --deals 2500 --gen-id gen2_paired \\
        --registry /content/drive/.../v7_league_registry.json

    # Diagnose losses from any existing arena tournament JSON
    python tools/promote_v7_gen.py diagnose \\
        --arena-json training_artifacts/v7_rust_run1/arena_v7_v020_500upd_1600g.json \\
        --target v7_ppo

    # Evaluate/register an arena JSON against promotion gates
    python tools/promote_v7_gen.py arena \\
        --arena-json path/to/arena_4800g.json \\
        --candidate-policy v7_ppo --champion-policy v7_sl \\
        --gen-id gen2_paired --checkpoint path/to/gen2.pt \\
        --registry training_artifacts/v7_league/registry.json
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_REGISTRY = ROOT / "training_artifacts" / "v7_league" / "registry.json"


def load_registry(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "schema_version": "v7_league_registry_v1",
        "current_champion": None,
        "generations": [],
    }


def save_registry(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def summarize_arena_policy(games: list[dict], policy_name: str) -> dict[str, Any]:
    """Compute per-policy aggregate stats and paired CI95 from arena `games` list."""
    scores: list[float] = []
    deal_scores: dict[int, list[float]] = {}
    won = self_draw = big_win = flush = blowup = unready = 0
    dealt_in_sum = 0
    kongs_sum = 0

    for g in games:
        d_idx = int(g.get("deal_idx", g.get("seed", 0)))
        for s in g.get("seats", ()):
            if s.get("policy") != policy_name:
                continue
            sc = float(s["score"])
            scores.append(sc)
            deal_scores.setdefault(d_idx, []).append(sc)
            won += int(bool(s.get("won")))
            self_draw += int(bool(s.get("self_draw")))
            big_win += int(bool(s.get("big_win")))
            flush += int(bool(s.get("flush")))
            blowup += int(bool(s.get("blowup")))
            unready += int(bool(s.get("unready_end")))
            dealt_in_sum += int(s.get("dealt_in", 0))
            kongs_sum += int(s.get("kongs", 0))

    n = len(scores)
    if n == 0:
        return {"n": 0}
    deal_means = [float(np.mean(v)) for v in deal_scores.values()]
    mean_sc = float(np.mean(scores))
    sd = float(np.std(deal_means, ddof=1)) if len(deal_means) > 1 else 0.0
    ci95 = 1.96 * sd / math.sqrt(max(1, len(deal_means)))
    return {
        "n": n,
        "deals": len(deal_means),
        "net_score": round(mean_sc, 4),
        "ci95": round(ci95, 4),
        "hu_rate": round(won / n, 4),
        "self_draw_rate": round(self_draw / n, 4),
        "dealin_per_game": round(dealt_in_sum / n, 4),
        "big_win_rate": round(big_win / n, 4),
        "flush_rate": round(flush / n, 4),
        "blowup_rate": round(blowup / n, 4),
        "unready_end_rate": round(unready / n, 4),
        "kongs_per_game": round(kongs_sum / n, 4),
    }


def paired_margin_from_arena(games: list[dict], pol_a: str, pol_b: str) -> dict[str, Any]:
    """Compute exact same-deal paired score difference `pol_a - pol_b` and 95% CI."""
    by_deal_a: dict[int, list[float]] = {}
    by_deal_b: dict[int, list[float]] = {}
    for g in games:
        d_idx = int(g.get("deal_idx", g.get("seed", 0)))
        for s in g.get("seats", ()):
            p = s.get("policy")
            if p == pol_a:
                by_deal_a.setdefault(d_idx, []).append(float(s["score"]))
            elif p == pol_b:
                by_deal_b.setdefault(d_idx, []).append(float(s["score"]))
    common = sorted(set(by_deal_a) & set(by_deal_b))
    if not common:
        return {"deals": 0, "diff": 0.0, "ci95": 0.0, "significant": False}
    diffs = [float(np.mean(by_deal_a[d])) - float(np.mean(by_deal_b[d])) for d in common]
    mean_d = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    ci95 = 1.96 * sd / math.sqrt(len(diffs))
    return {
        "deals": len(common),
        "diff": round(mean_d, 4),
        "ci95": round(ci95, 4),
        "significant": abs(mean_d) > ci95 and len(common) >= 20,
    }


def diagnose_arena_losses(games: list[dict], target_policy: str, top_worst: int = 10) -> dict[str, Any]:
    """Cluster all negative-score games & blowups of `target_policy` into actionable loss buckets."""
    total_seats = 0
    neg_seats = 0
    neg_pts = 0.0
    blowup_seats = 0

    buckets: dict[str, dict[str, Any]] = {
        "dealin_normal": {"count": 0, "pts": 0.0, "desc": "点炮丢分(对手非清一色)"},
        "dealin_vs_flush": {"count": 0, "pts": 0.0, "desc": "给清一色对手点炮/重赔"},
        "opp_selfdraw_or_kong": {"count": 0, "pts": 0.0, "desc": "未放炮但被自摸/杠钱压制"},
        "unready_chajiao": {"count": 0, "pts": 0.0, "desc": "流局无叫被查叫/退税"},
    }
    worst_cases: list[dict[str, Any]] = []

    for g in games:
        seats = g.get("seats", ())
        opp_has_flush = any(s.get("flush") and s.get("policy") != target_policy for s in seats)
        for s in seats:
            if s.get("policy") != target_policy:
                continue
            total_seats += 1
            sc = float(s["score"])
            if sc >= 0:
                continue
            neg_seats += 1
            neg_pts += sc
            if s.get("blowup"):
                blowup_seats += 1

            dealt_in = int(s.get("dealt_in", 0))
            unready = bool(s.get("unready_end"))
            if unready:
                bkey = "unready_chajiao"
            elif dealt_in > 0 and opp_has_flush:
                bkey = "dealin_vs_flush"
            elif dealt_in > 0:
                bkey = "dealin_normal"
            else:
                bkey = "opp_selfdraw_or_kong"

            buckets[bkey]["count"] += 1
            buckets[bkey]["pts"] += sc

            worst_cases.append(
                {
                    "seed": g.get("seed"),
                    "dealer": g.get("dealer"),
                    "seat": s.get("seat"),
                    "score": sc,
                    "won": bool(s.get("won")),
                    "dealt_in": dealt_in,
                    "unready_end": unready,
                    "opp_flush": opp_has_flush,
                    "bucket": bkey,
                }
            )

    worst_cases.sort(key=lambda x: x["score"])
    summary = summarize_arena_policy(games, target_policy)
    for b in buckets.values():
        b["pts"] = round(b["pts"], 1)
        b["share_of_neg_pts"] = round((b["pts"] / neg_pts) if neg_pts < 0 else 0.0, 4)

    return {
        "policy": target_policy,
        "overall": summary,
        "total_seats": total_seats,
        "negative_seats": neg_seats,
        "negative_total_pts": round(neg_pts, 1),
        "blowup_seats": blowup_seats,
        "loss_buckets": buckets,
        "worst_cases": worst_cases[:top_worst],
    }


def evaluate_promotion_decision(
    *,
    neural_score: float | None = None,
    neural_ci95: float | None = None,
    arena_vs_champ: dict[str, Any] | None = None,
    cand_stats: dict[str, Any] | None = None,
    champ_stats: dict[str, Any] | None = None,
    min_neural_lcb: float = 0.0,
    min_arena_diff: float = 0.05,
    max_blowup_regression: float = 0.010,
) -> tuple[bool, list[str]]:
    """Decide monotonic promotion with transparent, auditable gate checks."""
    reasons: list[str] = []
    passed = True

    if neural_score is not None and neural_ci95 is not None:
        lcb = neural_score - neural_ci95
        if lcb > min_neural_lcb:
            reasons.append(f"PASS neural gate: {neural_score:+.4f} ±{neural_ci95:.4f} (LCB={lcb:+.4f} > {min_neural_lcb:+.4f})")
        else:
            passed = False
            reasons.append(f"FAIL neural gate: {neural_score:+.4f} ±{neural_ci95:.4f} (LCB={lcb:+.4f} <= {min_neural_lcb:+.4f})")

    if arena_vs_champ is not None and arena_vs_champ.get("deals", 0) > 0:
        diff = float(arena_vs_champ["diff"])
        ci = float(arena_vs_champ["ci95"])
        if diff >= min_arena_diff and diff > ci:
            reasons.append(f"PASS arena paired gate: {diff:+.4f} ±{ci:.4f} (significant >= {min_arena_diff:+.2f})")
        else:
            passed = False
            reasons.append(f"FAIL arena paired gate: {diff:+.4f} ±{ci:.4f} (need significant >= {min_arena_diff:+.2f})")

    if cand_stats and champ_stats and "blowup_rate" in cand_stats and "blowup_rate" in champ_stats:
        delta_bu = float(cand_stats["blowup_rate"]) - float(champ_stats["blowup_rate"])
        if delta_bu <= max_blowup_regression:
            reasons.append(f"PASS defense guardrail: blowup delta {delta_bu:+.4f} <= {max_blowup_regression:+.4f}")
        else:
            passed = False
            reasons.append(f"FAIL defense guardrail: blowup delta {delta_bu:+.4f} > {max_blowup_regression:+.4f}")

    return passed, reasons


def _cmd_neural(args: argparse.Namespace) -> None:
    import torch
    from engine.config import active_rule_config
    from policies.tile_seq_policy import load_tile_seq_model
    from tools.train_v7_ppo import _amp_settings, _evaluate_paired_vs_anchor, _select_device

    device = _select_device(args.device)
    use_amp, amp_dtype = _amp_settings(device, args.no_amp)
    cfg = active_rule_config()

    cand, cand_meta = load_tile_seq_model(args.candidate, device)
    champ, champ_meta = load_tile_seq_model(args.champion, device)

    res = _evaluate_paired_vs_anchor(
        learner=cand,
        anchor=champ,
        num_deals=args.deals,
        eval_envs=args.num_envs,
        seed_start=args.seed_start,
        cfg=cfg,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
    )
    promoted, reasons = evaluate_promotion_decision(
        neural_score=res["score_vs_sl"],
        neural_ci95=res["ci95"],
        min_neural_lcb=args.min_lcb,
    )
    print(
        f"[Neural Gate] {args.candidate.name} vs {args.champion.name} | "
        f"{res['deals']} deals ({res['games']} games, {res['elapsed_sec']}s) | "
        f"score={res['score_vs_sl']:+.4f} ±{res['ci95']:.4f} | PROMOTE={promoted}"
    )
    for r in reasons:
        print("  -", r)

    if args.registry and args.gen_id:
        reg = load_registry(args.registry)
        entry = {
            "gen_id": args.gen_id,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "checkpoint": str(args.candidate),
            "parent_champion": str(args.champion),
            "checkpoint_update": cand_meta.get("update"),
            "neural_gate": res,
            "promoted": promoted,
            "gate_reasons": reasons,
        }
        reg["generations"].append(entry)
        if promoted:
            reg["current_champion"] = args.gen_id
        save_registry(args.registry, reg)
        print(f"Updated registry: {args.registry} (current_champion={reg['current_champion']})")


def _cmd_arena(args: argparse.Namespace) -> None:
    arena_json = args.arena_json
    if arena_json is None:
        if not args.candidate_ckpt or not args.champion_ckpt or not args.out:
            raise SystemExit("Running arena requires --candidate-ckpt, --champion-ckpt, and --out (or pass --arena-json)")
        cmd = [
            sys.executable,
            str(ROOT / "tools" / "run_arena_tournament.py"),
            "--policies",
            f"{args.candidate_policy},{args.champion_policy},assistant_det,v9_flush_push_cal_det",
            "--v7-ppo-checkpoint",
            str(args.candidate_ckpt),
            "--v7-sl-checkpoint",
            str(args.champion_ckpt),
            "--deals",
            str(args.deals),
            "--seed-start",
            str(args.seed_start),
            "--workers",
            str(args.workers),
            "--no-s4",
            "--out",
            str(args.out),
        ]
        subprocess.run(cmd, check=True)
        arena_json = args.out

    data = json.loads(arena_json.read_text(encoding="utf-8"))
    games = data.get("games", [])
    cand_stats = summarize_arena_policy(games, args.candidate_policy)
    champ_stats = summarize_arena_policy(games, args.champion_policy)
    vs_champ = paired_margin_from_arena(games, args.candidate_policy, args.champion_policy)
    vs_asst = paired_margin_from_arena(games, args.candidate_policy, "assistant_det")
    vs_v9 = paired_margin_from_arena(games, args.candidate_policy, "v9_flush_push_cal_det")

    promoted, reasons = evaluate_promotion_decision(
        arena_vs_champ=vs_champ,
        cand_stats=cand_stats,
        champ_stats=champ_stats,
        min_arena_diff=args.min_diff,
        max_blowup_regression=args.max_blowup_regression,
    )
    print(f"[Arena Gate] {arena_json.name} ({len(games)} games)")
    print(f"  candidate ({args.candidate_policy}): {cand_stats}")
    print(f"  champion  ({args.champion_policy}): {champ_stats}")
    print(f"  paired vs champion     : {vs_champ}")
    print(f"  paired vs assistant_det: {vs_asst}")
    print(f"  paired vs v9           : {vs_v9}")
    print(f"  PROMOTE={promoted}")
    for r in reasons:
        print("  -", r)

    if args.registry and args.gen_id:
        reg = load_registry(args.registry)
        entry = {
            "gen_id": args.gen_id,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "checkpoint": str(args.candidate_ckpt or ""),
            "arena_json": str(arena_json),
            "arena_games": len(games),
            "candidate_stats": cand_stats,
            "paired_vs_champion": vs_champ,
            "paired_vs_assistant_det": vs_asst,
            "paired_vs_v9": vs_v9,
            "promoted": promoted,
            "gate_reasons": reasons,
        }
        reg["generations"].append(entry)
        if promoted:
            reg["current_champion"] = args.gen_id
        save_registry(args.registry, reg)
        print(f"Updated registry: {args.registry} (current_champion={reg['current_champion']})")


def _cmd_diagnose(args: argparse.Namespace) -> None:
    data = json.loads(args.arena_json.read_text(encoding="utf-8"))
    games = data.get("games", [])
    report = diagnose_arena_losses(games, args.target, top_worst=args.top_worst)
    print(f"=== Loss Diagnostic: {args.target} ({report['total_seats']} seats) ===")
    print("Overall:", report["overall"])
    print(f"Negative games: {report['negative_seats']} ({report['negative_total_pts']:+.1f} pts), blowups(<= -6): {report['blowup_seats']}")
    print("Loss buckets:")
    for k, b in report["loss_buckets"].items():
        print(f"  - {k:20s} ({b['desc']}): count={b['count']:4d} | pts={b['pts']:+7.1f} | share={b['share_of_neg_pts']*100:5.1f}%")
    print(f"Top {len(report['worst_cases'])} worst seats:")
    for w in report["worst_cases"]:
        print(f"  seed={w['seed']} dealer={w['dealer']} seat={w['seat']} sc={w['score']:+.0f} bucket={w['bucket']} dealt_in={w['dealt_in']} opp_flush={w['opp_flush']}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def _cmd_show(args: argparse.Namespace) -> None:
    reg = load_registry(args.registry)
    print(f"=== v7 League Registry ({args.registry}) ===")
    print(f"Current champion: {reg.get('current_champion')}")
    for g in reg.get("generations", []):
        st = g.get("candidate_stats") or {}
        ng = g.get("neural_gate") or {}
        va = g.get("paired_vs_assistant_det") or {}
        print(
            f"- {g['gen_id']:22s} | promoted={str(g.get('promoted')):5s} | "
            f"net={st.get('net_score', '—')} | vs_asst={va.get('diff', '—')} | "
            f"neural_vs_champ={ng.get('score_vs_sl', '—')} | bu={st.get('blowup_rate', '—')}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="v7 Generational Promotion Gate & League Registry")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_neu = sub.add_parser("neural", help="Fast RustVecEnv 4-seat paired neural duel")
    p_neu.add_argument("--candidate", type=Path, required=True)
    p_neu.add_argument("--champion", type=Path, required=True)
    p_neu.add_argument("--deals", type=int, default=2500, help="Deals (x4 rotations = 10,000 games)")
    p_neu.add_argument("--num-envs", type=int, default=512)
    p_neu.add_argument("--seed-start", type=int, default=700_000)
    p_neu.add_argument("--min-lcb", type=float, default=0.0, help="Require score - ci95 > min_lcb")
    p_neu.add_argument("--device", type=str, default="auto")
    p_neu.add_argument("--no-amp", action="store_true")
    p_neu.add_argument("--gen-id", type=str, default=None)
    p_neu.add_argument("--registry", type=Path, default=None)
    p_neu.set_defaults(func=_cmd_neural)

    p_ar = sub.add_parser("arena", help="Cross-engine 4,800-game rule+champion promotion gate")
    p_ar.add_argument("--arena-json", type=Path, default=None, help="Inspect existing arena JSON instead of running")
    p_ar.add_argument("--candidate-ckpt", type=Path, default=None)
    p_ar.add_argument("--champion-ckpt", type=Path, default=None)
    p_ar.add_argument("--candidate-policy", type=str, default="v7_ppo")
    p_ar.add_argument("--champion-policy", type=str, default="v7_sl")
    p_ar.add_argument("--deals", type=int, default=1200, help="Independent deals (x4 = 4,800 games)")
    p_ar.add_argument("--seed-start", type=int, default=600_000)
    p_ar.add_argument("--workers", type=int, default=8)
    p_ar.add_argument("--min-diff", type=float, default=0.05)
    p_ar.add_argument("--max-blowup-regression", type=float, default=0.010)
    p_ar.add_argument("--out", type=Path, default=None)
    p_ar.add_argument("--gen-id", type=str, default=None)
    p_ar.add_argument("--registry", type=Path, default=None)
    p_ar.set_defaults(func=_cmd_arena)

    p_diag = sub.add_parser("diagnose", help="Cluster loss & blowup causes from an arena JSON")
    p_diag.add_argument("--arena-json", type=Path, required=True)
    p_diag.add_argument("--target", type=str, default="v7_ppo")
    p_diag.add_argument("--top-worst", type=int, default=10)
    p_diag.add_argument("--out", type=Path, default=None)
    p_diag.set_defaults(func=_cmd_diagnose)

    p_show = sub.add_parser("show", help="Print league registry leaderboard")
    p_show.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    p_show.set_defaults(func=_cmd_show)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
