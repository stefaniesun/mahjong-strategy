"""Paired 4-seat-rotated ablation benchmark: System 2 BeliefRolloutPolicy vs raw TileSeqPolicy.

Uses mathematically exact branch-on-override replay:
- Plays 1 deterministic pure-base game (`g_ref`) per deal, caching decision points.
- Evaluates `BeliefRolloutPolicy` on each seat `s` along `g_ref`:
  * If `search` never overrides `base` for seat `s`, seat `s`'s score equals `ref_scores[s]` exactly.
  * On the first turn `k` where `search` overrides `base`, forks `g_ref` right at turn `k`,
    applies the overridden action, and plays the remainder of the game to exact completion
    with `search` at seat `s` and `base` at the other 3 seats.
- 100% mathematically identical to running all 4 full rotations from scratch, ~3.5x faster,
  and logs exact per-trigger & per-override score deltas.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant.recorder import PublicRecorder
from engine.config import RuleConfig, active_rule_config
from engine.game import Game
from engine.tiles import tile_to_str
from play.ai import DEFAULT_V7_PPO
from play.session import next_actor
from policies.belief_rollout_search import BeliefRolloutPolicy, SearchConfig
from policies.tile_seq_policy import TileSeqPolicy

_W_BASE: TileSeqPolicy | None = None
_W_SEARCH: BeliefRolloutPolicy | None = None
_W_CFG: RuleConfig | None = None


def _init_worker(ckpt_str: str, search_cfg_dict: dict, max_fan: int, self_draw_mode: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)
    global _W_BASE, _W_SEARCH, _W_CFG
    _W_BASE = TileSeqPolicy(ckpt_str, device="cpu", stochastic=False)
    _W_SEARCH = BeliefRolloutPolicy(ckpt_str, device="cpu", config=SearchConfig(**search_cfg_dict))
    base_cfg = active_rule_config()
    _W_CFG = RuleConfig(
        base_score=base_cfg.base_score,
        ming_gang_each=base_cfg.ming_gang_each,
        buji_gang_each=base_cfg.buji_gang_each,
        max_fan=max_fan,
        self_draw_mode=self_draw_mode,
    )


def _act_str(act) -> str:
    if act.tile is not None:
        return f"{act.kind.value}:{tile_to_str(act.tile)}"
    return act.kind.value


def _eval_deal_batch(seeds: list[int]) -> dict:
    assert _W_BASE is not None and _W_SEARCH is not None and _W_CFG is not None
    deal_diffs: list[float] = []
    tot_decisions = 0
    tot_searched = 0
    tot_overrides = 0
    trigger_counts: Counter[str] = Counter()
    override_counts: Counter[str] = Counter()
    override_seat_deltas: dict[str, list[float]] = defaultdict(list)
    override_examples: list[dict] = []

    t0 = time.perf_counter()
    for seed in seeds:
        dealer = seed % 4
        # 1. Play pure-base reference game once, storing snapshots right before each play decision
        g_ref = Game(seed=seed, dealer=dealer, config=_W_CFG)
        g_ref.reset()
        r_ref = PublicRecorder(g_ref)
        ref_turns: list[tuple[int, object, object, list, object]] = []

        while not g_ref.state.finished:
            a = next_actor(g_ref)
            if a is None:
                break
            leg = g_ref.legal_actions(a)
            act_base = _W_BASE.choose_from_game(g_ref.state, r_ref, a, leg)
            if g_ref.state.phase == "play" and len(leg) > 1:
                g_cp, r_cp = copy.deepcopy((g_ref, r_ref))
                ref_turns.append((a, g_cp, r_cp, list(leg), act_base))
            r_ref.step(a, act_base)
        ref_scores = list(g_ref.state.scores)

        # 2. Evaluate all 4 seats via exact branch-on-override
        rot_scores = list(float(x) for x in ref_scores)
        for s_seat in range(4):
            # Deterministic per-(deal, seat) search counter
            _W_SEARCH._call_counter = seed * 10 + s_seat
            seat_turns = [t for t in ref_turns if t[0] == s_seat]
            forked_game = None
            forked_rec = None
            first_override_info = None
            seat_override_reasons: set[str] = set()

            for a, g_snap, r_snap, leg, act_base in seat_turns:
                tot_decisions += 1
                act_s, diag = _W_SEARCH.choose_with_diagnostics(g_snap.state, r_snap, a, leg)
                if diag.get("searched"):
                    tot_searched += 1
                    rsn = str(diag.get("reason") or "other")
                    trigger_counts[rsn] += 1
                    if act_s != act_base:
                        tot_overrides += 1
                        override_counts[rsn] += 1
                        seat_override_reasons.add(rsn)
                        forked_game, forked_rec = copy.deepcopy((g_snap, r_snap))
                        forked_rec.step(a, act_s)
                        first_override_info = {
                            "seed": seed,
                            "seat": s_seat,
                            "wall": len(g_snap.state.wall),
                            "reason": rsn,
                            "base": _act_str(act_base),
                            "search": _act_str(act_s),
                            "cands": diag.get("candidates", []),
                        }
                        break

            if forked_game is not None and forked_rec is not None:
                # Continue playing out the forked rotation to exact completion
                while not forked_game.state.finished:
                    a = next_actor(forked_game)
                    if a is None:
                        break
                    leg = forked_game.legal_actions(a)
                    if a == s_seat:
                        tot_decisions += 1
                        act_s, diag = _W_SEARCH.choose_with_diagnostics(forked_game.state, forked_rec, a, leg)
                        if diag.get("searched"):
                            tot_searched += 1
                            rsn = str(diag.get("reason") or "other")
                            trigger_counts[rsn] += 1
                            if diag.get("overrode"):
                                tot_overrides += 1
                                override_counts[rsn] += 1
                                seat_override_reasons.add(rsn)
                        act_use = act_s
                    else:
                        act_use = _W_BASE.choose_from_game(forked_game.state, forked_rec, a, leg)
                    forked_rec.step(a, act_use)

                sc = float(forked_game.state.scores[s_seat])
                rot_scores[s_seat] = sc
                delta = sc - float(ref_scores[s_seat])
                for rsn in seat_override_reasons:
                    override_seat_deltas[rsn].append(delta)
                if first_override_info is not None and len(override_examples) < 12:
                    first_override_info["delta"] = delta
                    override_examples.append(first_override_info)

        # Since sum(ref_scores) == 0, mean(rot_scores) == mean(rot_scores - ref_scores) exactly!
        deal_diffs.append(float(np.mean(rot_scores)))

    elapsed = time.perf_counter() - t0
    return {
        "deal_diffs": deal_diffs,
        "tot_decisions": tot_decisions,
        "tot_searched": tot_searched,
        "tot_overrides": tot_overrides,
        "trigger_counts": dict(trigger_counts),
        "override_counts": dict(override_counts),
        "override_seat_deltas": {k: v for k, v in override_seat_deltas.items()},
        "override_examples": override_examples,
        "elapsed": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired ablation of System 2 BeliefRolloutPolicy vs raw neural policy")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_V7_PPO)
    parser.add_argument("--deals", type=int, default=200, help="Paired deals (x4 rotations = 4*deals games)")
    parser.add_argument("--seed-start", type=int, default=920_000)
    parser.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4) - 2))
    parser.add_argument("--worlds", type=int, default=24)
    parser.add_argument("--max-cands", type=int, default=3)
    parser.add_argument("--min-cand-prob", type=float, default=0.04)
    parser.add_argument("--mode", type=str, choices=["full", "hybrid", "neural"], default="neural")
    parser.add_argument("--max-plies", type=int, default=12)
    parser.add_argument("--endgame-full-wall", type=int, default=20)
    parser.add_argument("--trigger-top1", type=float, default=0.85)
    parser.add_argument("--max-uncertain-wall", type=int, default=24)
    parser.add_argument("--trigger-claim", type=float, default=0.95)
    parser.add_argument("--prior-weight", type=float, default=0.15)
    parser.add_argument("--z-guard", type=float, default=0.60)
    parser.add_argument("--min-lcb-gain", type=float, default=0.12)
    parser.add_argument("--max-fan", type=int, default=3)
    parser.add_argument("--self-draw-mode", type=str, default="add_di")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    scfg = SearchConfig(
        num_worlds=args.worlds,
        max_candidates=args.max_cands,
        min_cand_prob=args.min_cand_prob,
        trigger_top1_prob=args.trigger_top1,
        max_uncertain_wall=args.max_uncertain_wall,
        trigger_claim_prob=args.trigger_claim,
        rollout_mode=args.mode,
        max_plies=args.max_plies,
        endgame_full_wall=args.endgame_full_wall,
        prior_weight=args.prior_weight,
        z_guard=args.z_guard,
        min_lcb_gain=args.min_lcb_gain,
    )
    scfg_dict = scfg.__dict__.copy()

    all_seeds = list(range(args.seed_start, args.seed_start + args.deals))
    chunk_sz = max(1, math.ceil(len(all_seeds) / max(1, args.workers * 2)))
    chunks = [all_seeds[i : i + chunk_sz] for i in range(0, len(all_seeds), chunk_sz)]

    t0 = time.perf_counter()
    deal_diffs: list[float] = []
    tot_decisions = 0
    tot_searched = 0
    tot_overrides = 0
    trigger_counts: Counter[str] = Counter()
    override_counts: Counter[str] = Counter()
    override_deltas: dict[str, list[float]] = defaultdict(list)
    examples: list[dict] = []

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(args.ckpt), scfg_dict, args.max_fan, args.self_draw_mode),
    ) as ex:
        for ci, res in enumerate(ex.map(_eval_deal_batch, chunks), 1):
            deal_diffs.extend(res["deal_diffs"])
            tot_decisions += res["tot_decisions"]
            tot_searched += res["tot_searched"]
            tot_overrides += res["tot_overrides"]
            trigger_counts.update(res["trigger_counts"])
            override_counts.update(res["override_counts"])
            for k, vals in res["override_seat_deltas"].items():
                override_deltas[k].extend(vals)
            if len(examples) < 12:
                examples.extend(res["override_examples"][: 12 - len(examples)])
            cur_mean = float(np.mean(deal_diffs))
            print(
                f"  [chunk {ci:2d}/{len(chunks)}] deals={len(deal_diffs):3d}/{args.deals} "
                f"mean={cur_mean:+.4f} searched={tot_searched} overrides={tot_overrides} "
                f"({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    wall_elapsed = time.perf_counter() - t0
    arr = np.asarray(deal_diffs, dtype=np.float64)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    ci95 = 1.96 * sd / math.sqrt(max(1, len(arr)))
    z = mean / (sd / math.sqrt(max(1, len(arr)))) if sd > 0 else 0.0

    n_games = len(arr) * 4
    print(
        f"\n=== System 2 BeliefRollout Ablation ({args.mode}, K={args.worlds}, plies={args.max_plies}) ==="
    )
    print(f"Deals: {len(arr)} ({n_games} paired games, wall={wall_elapsed:.1f}s)")
    print(f"Paired Net Score vs raw Gen3: {mean:+.4f} ±{ci95:.4f} (z={z:+.2f}, LCB={mean-ci95:+.4f})")
    print(
        f"Play Decisions: {tot_decisions} | Searched: {tot_searched} ({tot_searched/max(1,tot_decisions)*100:.1f}%) | "
        f"Overrides: {tot_overrides} ({tot_overrides/max(1,tot_decisions)*100:.2f}%)"
    )
    print("Per-Trigger Breakdown (exact seat_delta vs pure Gen3 on overridden rotations):")
    for rsn in sorted(set(trigger_counts) | set(override_counts)):
        tc = trigger_counts[rsn]
        oc = override_counts[rsn]
        dvals = override_deltas.get(rsn, [])
        if dvals:
            dm = float(np.mean(dvals))
            ds = float(np.std(dvals, ddof=1)) if len(dvals) > 1 else 0.0
            dci = 1.96 * ds / math.sqrt(len(dvals))
            print(f"  - {rsn:16s}: triggers={tc:5d} | overrides={oc:4d} ({oc/max(1,tc)*100:4.1f}%) | seat_delta={dm:+.3f} ±{dci:.3f} (n={len(dvals)})")
        else:
            print(f"  - {rsn:16s}: triggers={tc:5d} | overrides={oc:4d}")
    if examples:
        print("\nSample Overrides:")
        for ex_i in examples[:8]:
            print(
                f"  seed={ex_i['seed']} seat={ex_i['seat']} wall={ex_i['wall']:2d} [{ex_i['reason']}] "
                f"{ex_i['base']} -> {ex_i['search']} | delta={ex_i['delta']:+.1f}"
            )

    summary = {
        "config": scfg_dict,
        "deals": len(arr),
        "games": n_games,
        "mean_score_vs_base": round(mean, 5),
        "ci95": round(ci95, 5),
        "z": round(z, 3),
        "wall_sec": round(wall_elapsed, 2),
        "decisions": tot_decisions,
        "searched": tot_searched,
        "overrides": tot_overrides,
        "trigger_counts": dict(trigger_counts),
        "override_counts": dict(override_counts),
        "override_mean_delta": {
            k: {"n": len(v), "mean": round(float(np.mean(v)), 4)} for k, v in override_deltas.items()
        },
        "examples": examples,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
