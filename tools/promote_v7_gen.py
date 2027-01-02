"""Generational Promotion Gate, League Registry & Loss-Clustering Diagnostic for v7 TileSeqNet.

Provides a unified, tamper-resistant, monotonic promotion discipline for continuous RL iteration:
1. `neural` (Tier 1): Fast RustVecEnv 4-seat rotated paired duel (`--deals 2500` = 10,000 games,
   CI95 ~ ±0.10) proving statistically significant strength gain over the current champion.
   Records Tier 1 evidence (with SHA-256 weight fingerprints, parent champion ID, threshold,
   and original pass/fail conclusion) without bypassing Tier 2.
2. `arena` (Tier 2): Cross-engine 4,800-game (`--deals 1200`) anti-regression audit against live
   rule anchors (`assistant_det`, `v9_flush_push_cal_det`, and current champion). Verifies:
   - Completeness (non-empty, finished=True, no duplicate records, minimum deals & paired deals);
   - Exact SHA-256 provenance matching Tier 1, CLI checkpoints, and arena JSON metadata;
   - Tier 1 original pass verdict (never overrides a failed Tier 1 under custom `--min-lcb`);
   - Disjoint seed namespaces & full interval overlap checks;
   - File-locked registry commit protecting against concurrent champion changes and in-place
     overwrites of already-promoted generations.
3. `diagnose`: Clusters a policy's losses & blowups from any arena JSON into actionable buckets
   plus exact event-level score breakdown when recorded by `run_arena_tournament.py`.
4. `show`: Prints the generational league leaderboard from `registry.json`.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.arena_integrity import completed_deals

DEFAULT_REGISTRY = ROOT / "training_artifacts" / "v7_league" / "registry.json"

# Disjoint seed namespaces (training >= 10,000,000; internal eval = 2,000,000;
# historical fixed regression = 600,000):
NEURAL_SEED_BASE = 3_000_000
NEURAL_SEED_STRIDE = 100_000
ARENA_SEED_BASE = 4_000_000
ARENA_SEED_STRIDE = 100_000


def _git_head_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return None


def _rule_config_dict(cfg: Any) -> dict[str, Any]:
    return {
        "base_score": int(cfg.base_score),
        "max_fan": int(cfg.max_fan),
        "self_draw_mode": str(cfg.self_draw_mode),
        "enable_heavenly_hand": bool(cfg.enable_heavenly_hand),
        "enable_earthly_hand": bool(cfg.enable_earthly_hand),
        "enable_eighteen_arhats": bool(cfg.enable_eighteen_arhats),
        "ming_gang_each": int(cfg.ming_gang_each),
        "buji_gang_each": int(cfg.buji_gang_each),
    }


def _validate_rule_config(
    raw: Any,
    expected: dict[str, Any],
    *,
    label: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Strictly verify a rule_config dict has all RuleConfig fields and matches `expected` exactly."""
    from engine.config import RuleConfig

    if not isinstance(raw, dict) or len(raw) == 0:
        return None, f"FAIL rule_config ({label}): missing or empty rule_config"
    missing = [k for k in expected if k not in raw]
    if missing:
        return None, f"FAIL rule_config ({label}): missing required field(s) {missing}"
    extra = [k for k in raw if k not in expected]
    if extra:
        return None, f"FAIL rule_config ({label}): unexpected field(s) {extra}"
    try:
        parsed = RuleConfig.from_mapping(dict(raw))
    except (TypeError, ValueError) as exc:
        return None, f"FAIL rule_config ({label}): invalid RuleConfig ({exc})"
    canon = _rule_config_dict(parsed)
    mismatches = [
        f"{k}={raw[k]!r}!=expected {expected[k]!r}"
        for k in expected
        if type(raw[k]) is not type(expected[k]) or raw[k] != expected[k]
    ]
    if mismatches:
        return canon, f"FAIL rule_config ({label}): mismatch ({', '.join(mismatches)})"
    return canon, None


def sync_registry_from_base(
    target_path: Path,
    base_path: Path = DEFAULT_REGISTRY,
) -> dict[str, Any]:
    """Merge missing historical generations & seed_ledger entries from `base_path` into `target_path`.

    Protects existing entries and `current_champion` on `target_path` while guaranteeing that
    pre-existing Drive registries automatically inherit newly added historical failure records
    (e.g., `gen4_v8_multirule` seed range `[3200000..3202499]`) and `seed_ledger` namespaces.
    """
    import copy

    base = load_registry(base_path)
    with registry_lock(target_path):
        if not target_path.is_file():
            save_registry(target_path, copy.deepcopy(base))
            return {
                "created": True,
                "added_generations": [g.get("gen_id") for g in base.get("generations", [])],
                "updated_ledger_keys": list((base.get("seed_ledger") or {}).keys()),
                "total_generations": len(base.get("generations", [])),
            }

        target = load_registry(target_path)
        added_gens: list[str] = []
        updated_ledger: list[str] = []

        base_ledger = base.get("seed_ledger")
        if isinstance(base_ledger, dict):
            t_ledger = target.setdefault("seed_ledger", {})
            for k, v in base_ledger.items():
                if k not in t_ledger:
                    t_ledger[k] = copy.deepcopy(v)
                    updated_ledger.append(k)

        t_gens = target.setdefault("generations", [])
        by_id = {g.get("gen_id"): g for g in t_gens if g.get("gen_id")}
        for bg in base.get("generations", []):
            gid = bg.get("gen_id")
            if not gid:
                continue
            if gid not in by_id:
                cloned = copy.deepcopy(bg)
                t_gens.append(cloned)
                by_id[gid] = cloned
                added_gens.append(str(gid))
            else:
                tg = by_id[gid]
                for backfill_k in ("neural_seed_start", "neural_seed_range", "arena_seed_start", "arena_seed_range", "rule_config"):
                    if backfill_k not in tg and backfill_k in bg:
                        tg[backfill_k] = copy.deepcopy(bg[backfill_k])
                if bg.get("arena_failures"):
                    existing_fails = tg.setdefault("arena_failures", [])
                    seen_ranges = {tuple(f.get("seed_range") or ()) for f in existing_fails}
                    for bf in bg["arena_failures"]:
                        sr = tuple(bf.get("seed_range") or ())
                        if sr not in seen_ranges:
                            existing_fails.append(copy.deepcopy(bf))
                            seen_ranges.add(sr)

        if target.get("current_champion") is None and base.get("current_champion") is not None:
            target["current_champion"] = base["current_champion"]

        if added_gens or updated_ledger or target != load_registry(target_path):
            save_registry(target_path, target)

        return {
            "created": False,
            "added_generations": added_gens,
            "updated_ledger_keys": updated_ledger,
            "total_generations": len(t_gens),
        }


def file_sha256(path: Path | str | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _champion_hash(reg: dict, parent_id: str | None) -> str:
    """Resolve the registered champion independently of the supplied opponent."""
    if not parent_id or reg.get("current_champion") != parent_id:
        raise ValueError("missing or changed current champion")
    records = [g for g in reg["generations"] if g.get("gen_id") == parent_id]
    if len(records) != 1 or records[0].get("promoted") is not True:
        raise ValueError("missing or ambiguous champion record")
    record = records[0]
    pinned = record.get("candidate_sha256")
    path = Path(record.get("checkpoint") or "")
    local = file_sha256(path if path.is_absolute() else ROOT / path)
    if pinned and local and pinned != local:
        raise ValueError("registered champion file changed")
    if not (pinned or local):
        raise ValueError("cannot verify champion weights")
    return pinned or local


@contextlib.contextmanager
def registry_lock(reg_path: Path, timeout_sec: float = 15.0) -> Iterator[None]:
    """Cross-platform atomic lockfile protecting concurrent registry read-modify-write."""
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = reg_path.with_suffix(reg_path.suffix + ".lock")
    deadline = time.monotonic() + timeout_sec
    fd: int | None = None
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"pid={os.getpid()} ts={time.time():.3f}\n".encode("ascii"))
            os.close(fd)
            fd = None
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for registry lock: {lock_path}")
            time.sleep(0.05)
    try:
        yield
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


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
    tmp = path.with_suffix(f".{os.getpid()}.tmp.json")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def upsert_generation(
    reg: dict[str, Any],
    gen_id: str,
    patch: dict[str, Any],
    *,
    allow_overwrite_promoted: bool = False,
) -> dict[str, Any]:
    """Merge `patch` into existing generation entry matching `gen_id`, or append a new one.

    Protects already-promoted generations from having their checkpoint or sha256 overwritten.
    """
    gens = reg.setdefault("generations", [])
    existing = next((g for g in gens if g.get("gen_id") == gen_id), None)
    if existing is None:
        entry = {"gen_id": gen_id}
        entry.update({k: v for k, v in patch.items() if v is not None})
        gens.append(entry)
        return entry

    if existing.get("promoted") and not allow_overwrite_promoted:
        new_sha = patch.get("candidate_sha256")
        old_sha = existing.get("candidate_sha256")
        new_ckpt = patch.get("checkpoint")
        old_ckpt = existing.get("checkpoint")
        if new_sha and old_sha and new_sha != old_sha:
            raise ValueError(
                f"Refusing to overwrite already-promoted generation '{gen_id}' with different weights "
                f"(existing sha256={old_sha[:12]}, new={new_sha[:12]}). Use a new --gen-id."
            )
        if new_ckpt and old_ckpt and str(new_ckpt) != str(old_ckpt):
            raise ValueError(
                f"Refusing to overwrite already-promoted generation '{gen_id}' checkpoint "
                f"('{old_ckpt}' -> '{new_ckpt}'). Use a new --gen-id."
            )

    for k, v in patch.items():
        if v is None:
            continue
        if k == "checkpoint" and v == "" and existing.get("checkpoint"):
            continue
        existing[k] = v
    return existing


def _extract_seed_intervals(
    reg: dict[str, Any] | None,
    *,
    exclude_gen_id: str | None,
    start_key: str,
    range_key: str,
    default_span: int,
) -> list[tuple[int, int, str]]:
    """Collect `(lo, hi, gen_id)` seed intervals already recorded in registry."""
    intervals: list[tuple[int, int, str]] = []
    if not reg:
        return intervals
    for g in reg.get("generations", []):
        gid = str(g.get("gen_id", ""))
        if exclude_gen_id is not None and gid == exclude_gen_id:
            continue
        if range_key == "arena_seed_range":
            for attempt in g.get("arena_failures", []):
                bounds = attempt.get("seed_range")
                if bounds:
                    intervals.append((int(bounds[0]), int(bounds[1]), gid))
        rng = g.get(range_key)
        if isinstance(rng, (list, tuple)) and len(rng) == 2 and rng[0] is not None and rng[1] is not None:
            intervals.append((int(rng[0]), int(rng[1]), gid))
        elif g.get(start_key) is not None:
            lo = int(g[start_key])
            deals = int(g.get("arena_deals") or (int(g.get("arena_games", 0)) // 4) or default_span)
            intervals.append((lo, lo + max(1, deals) - 1, gid))
    return intervals


def intervals_overlap(a_lo: int, a_hi: int, b_lo: int, b_hi: int) -> bool:
    return a_lo <= b_hi and b_lo <= a_hi


def choose_fresh_seed_start(
    reg: dict[str, Any] | None,
    requested: int | None,
    *,
    span: int = 1200,
    gen_id: str | None = None,
    base: int = ARENA_SEED_BASE,
    stride: int = ARENA_SEED_STRIDE,
    key: str = "arena_seed_start",
    range_key: str | None = None,
) -> tuple[int, bool]:
    """Select an unused promotion seed interval `[seed_start, seed_start + span - 1]`.

    Checks FULL interval overlap against all earlier generations (not just start equality).
    Returns `(seed_start, overlaps_existing)`.
    """
    rkey = range_key or key.replace("_start", "_range")
    other_intervals = _extract_seed_intervals(
        reg, exclude_gen_id=gen_id, start_key=key, range_key=rkey, default_span=span
    )
    if requested is not None:
        lo = int(requested)
        hi = lo + max(1, span) - 1
        overlaps = any(intervals_overlap(lo, hi, b_lo, b_hi) for b_lo, b_hi, _ in other_intervals)
        return lo, overlaps

    all_intervals = _extract_seed_intervals(
        reg, exclude_gen_id=None, start_key=key, range_key=rkey, default_span=span
    )
    cand = base
    while any(intervals_overlap(cand, cand + max(1, span) - 1, b_lo, b_hi) for b_lo, b_hi, _ in all_intervals):
        cand += stride
    return cand, False


def validate_arena_payload(
    data: dict[str, Any],
    *,
    candidate_policy: str,
    champion_policy: str,
    min_deals: int = 100,
    min_paired_deals: int = 20,
    require_full_rotation: bool = False,
) -> dict[str, Any]:
    """Audit arena JSON completeness, integrity, real seed bounds, and policy coverage."""
    errors: list[str] = []
    games = data.get("games")
    if not isinstance(games, list) or len(games) == 0:
        return {
            "ok": False,
            "errors": ["FAIL completeness: arena JSON contains 0 games"],
            "games_count": 0,
            "unique_deals": 0,
            "unfinished_games": 0,
            "duplicate_games": 0,
            "seed_min": None,
            "seed_max": None,
        }

    unfinished = 0
    duplicates = 0
    seen_keys: set[tuple[Any, Any, tuple[str, ...]]] = set()
    deal_counts: dict[int, int] = {}
    seeds: list[int] = []
    policies_seen: set[str] = set()

    for g in games:
        if g.get("finished") is not True:
            unfinished += 1
        seed = g.get("seed")
        if seed is not None:
            seeds.append(int(seed))
        d_idx = int(g.get("deal_idx", seed if seed is not None else -1))
        deal_counts[d_idx] = deal_counts.get(d_idx, 0) + 1
        lineup = tuple(str(x) for x in (g.get("lineup") or [s.get("policy", "") for s in g.get("seats", ())]))
        key = (d_idx, seed, g.get("dealer"), g.get("rot"), lineup)
        if key in seen_keys:
            duplicates += 1
        else:
            seen_keys.add(key)
        for s in g.get("seats", ()):
            if s.get("policy"):
                policies_seen.add(str(s["policy"]))

    unique_deals = len(deal_counts)
    incomplete_rotations = sum(1 for c in deal_counts.values() if c != 4) if data.get("rotate", True) else 0

    if unfinished > 0:
        errors.append(f"FAIL completeness: {unfinished} unfinished game(s) (finished=false)")
    if duplicates > 0:
        errors.append(f"FAIL completeness: {duplicates} duplicate game record(s)")
    if unique_deals < min_deals:
        errors.append(f"FAIL completeness: only {unique_deals} unique deals (need >= {min_deals})")
    if require_full_rotation:
        try:
            if data.get("rotate") is not True:
                raise ValueError("four rotations required")
            completed = completed_deals(games, seed_start=data.get("seed_start"), deals=data.get("deals"), rotate=True)
            if len(completed) != data["deals"]:
                raise ValueError("report is missing scheduled deals")
        except (ValueError, TypeError, AttributeError) as exc:
            errors.append(f"FAIL completeness: {exc}")
    for req_pol in (candidate_policy, champion_policy):
        if req_pol not in policies_seen:
            errors.append(f"FAIL completeness: required policy '{req_pol}' missing from arena games")

    if candidate_policy in policies_seen and champion_policy in policies_seen:
        pm = paired_margin_from_arena(games, candidate_policy, champion_policy)
        if pm["deals"] < min_paired_deals:
            errors.append(
                f"FAIL completeness: only {pm['deals']} paired deals between '{candidate_policy}' and "
                f"'{champion_policy}' (need >= {min_paired_deals})"
            )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "games_count": len(games),
        "unique_deals": unique_deals,
        "unfinished_games": unfinished,
        "duplicate_games": duplicates,
        "incomplete_rotations": incomplete_rotations,
        "seed_min": min(seeds) if seeds else data.get("seed_start"),
        "seed_max": max(seeds) if seeds else data.get("seed_start"),
        "policies_seen": sorted(policies_seen),
    }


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
    """Cluster negative-score games & blowups of `target_policy` plus exact event breakdown if present."""
    total_seats = 0
    neg_seats = 0
    neg_pts = 0.0
    blowup_seats = 0
    has_exact_flush_field = any(
        "dealt_in_to_flush" in s for g in games[:20] for s in g.get("seats", ())
    )
    has_exact_breakdown = any(
        "score_breakdown" in s for g in games[:20] for s in g.get("seats", ())
    )

    buckets: dict[str, dict[str, Any]] = {
        "dealin_normal": {"count": 0, "pts": 0.0, "desc": "点炮丢分(对手非清一色)"},
        "dealin_vs_flush": {
            "count": 0,
            "pts": 0.0,
            "desc": "给清一色对手点炮/重赔" if has_exact_flush_field else "点炮且同桌对手成清一色(旧战报近似)",
        },
        "opp_selfdraw_or_kong": {"count": 0, "pts": 0.0, "desc": "未放炮但被自摸/杠钱压制"},
        "unready_chajiao": {
            "count": 0,
            "pts": 0.0,
            "desc": "流局无叫被查叫/退税" if has_exact_breakdown else "流局未胡负分(旧战报近似)",
        },
    }
    event_totals: dict[str, float] = {
        "win_gain": 0.0,
        "dealin_normal": 0.0,
        "dealin_flush": 0.0,
        "opp_selfdraw": 0.0,
        "kong": 0.0,
        "chajiao": 0.0,
        "tax_refund": 0.0,
    }
    worst_cases: list[dict[str, Any]] = []

    for g in games:
        seats = g.get("seats", ())
        opp_has_flush = any(s.get("flush") and s.get("policy") != target_policy for s in seats)
        for s in seats:
            if s.get("policy") != target_policy:
                continue
            total_seats += 1
            sb = s.get("score_breakdown")
            if isinstance(sb, dict):
                for ek in event_totals:
                    event_totals[ek] += float(sb.get(ek, 0.0))

            sc = float(s["score"])
            if sc >= 0:
                continue
            neg_seats += 1
            neg_pts += sc
            if s.get("blowup"):
                blowup_seats += 1

            dealt_in = int(s.get("dealt_in", 0))
            if "dealt_in_to_flush" in s:
                dealt_to_flush = int(s.get("dealt_in_to_flush", 0)) > 0
            else:
                dealt_to_flush = dealt_in > 0 and opp_has_flush
            unready = bool(s.get("unready_end"))

            # When exact score_breakdown exists, pick the dominant negative cause (avoids mislabeling
            # a tenpai seat or a seat whose main loss was deal-in rather than a small chajiao)
            if isinstance(sb, dict):
                neg_parts = {
                    "dealin_vs_flush": float(sb.get("dealin_flush", 0.0)),
                    "dealin_normal": float(sb.get("dealin_normal", 0.0)),
                    "unready_chajiao": float(sb.get("chajiao", 0.0)) + float(sb.get("tax_refund", 0.0)),
                    "opp_selfdraw_or_kong": float(sb.get("opp_selfdraw", 0.0)) + min(0.0, float(sb.get("kong", 0.0))),
                }
                bkey = min(neg_parts, key=lambda k: neg_parts[k])
            elif unready:
                bkey = "unready_chajiao"
            elif dealt_to_flush:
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
                    "dealt_in_to_flush": int(s.get("dealt_in_to_flush", 0)) if "dealt_in_to_flush" in s else None,
                    "unready_end": unready,
                    "opp_flush": opp_has_flush,
                    "bucket": bkey,
                    "score_breakdown": sb if isinstance(sb, dict) else None,
                }
            )

    worst_cases.sort(key=lambda x: x["score"])
    summary = summarize_arena_policy(games, target_policy)
    for b in buckets.values():
        b["pts"] = round(b["pts"], 1)
        b["share_of_neg_pts"] = round((b["pts"] / neg_pts) if neg_pts < 0 else 0.0, 4)

    out: dict[str, Any] = {
        "policy": target_policy,
        "overall": summary,
        "exact_flush_dealin": has_exact_flush_field,
        "exact_score_breakdown": has_exact_breakdown,
        "total_seats": total_seats,
        "negative_seats": neg_seats,
        "negative_total_pts": round(neg_pts, 1),
        "blowup_seats": blowup_seats,
        "loss_buckets": buckets,
        "worst_cases": worst_cases[:top_worst],
    }
    if has_exact_breakdown and total_seats > 0:
        out["event_breakdown_total"] = {k: round(v, 2) for k, v in event_totals.items()}
        out["event_breakdown_per_game"] = {k: round(v / total_seats, 4) for k, v in event_totals.items()}
    return out


_BREAKDOWN_LABELS = {
    "win_gain": "胡牌得分",
    "dealin_normal": "普通点炮失分",
    "dealin_flush": "清一色点炮失分",
    "opp_selfdraw": "对手自摸失分",
    "kong": "杠钱净得失",
    "chajiao": "流局查叫净得失",
    "tax_refund": "流局无叫退税",
}


def compare_arena_policies(
    games: list[dict],
    candidate_policy: str,
    baseline_policy: str,
) -> dict[str, Any]:
    """Exact same-deal paired component diff (`candidate - baseline`) for generational triage.

    Breaks down the overall paired score margin into:
    - Core rates (hu, self_draw, flush, big_win, dealt_in, dealt_in_to_flush, blowup, unready_end, kongs)
    - Exact zero-residual score_breakdown components (win_gain, dealin_normal, dealin_flush,
      opp_selfdraw, kong, chajiao, tax_refund) whose paired deltas sum to exact overall score diff.
    - Ranked Gen-next optimization priorities.
    """
    metric_keys = (
        "score",
        "won",
        "self_draw",
        "flush",
        "big_win",
        "dealt_in",
        "dealt_in_to_flush",
        "blowup",
        "unready_end",
        "kongs",
    )
    breakdown_keys = tuple(_BREAKDOWN_LABELS.keys())

    by_deal_c: dict[int, list[dict]] = {}
    by_deal_b: dict[int, list[dict]] = {}
    has_breakdown = False
    for g in games:
        d_idx = int(g.get("deal_idx", g.get("seed", 0)))
        for s in g.get("seats", ()):
            p = s.get("policy")
            if p == candidate_policy:
                by_deal_c.setdefault(d_idx, []).append(s)
                if isinstance(s.get("score_breakdown"), dict):
                    has_breakdown = True
            elif p == baseline_policy:
                by_deal_b.setdefault(d_idx, []).append(s)
                if isinstance(s.get("score_breakdown"), dict):
                    has_breakdown = True

    common = sorted(set(by_deal_c) & set(by_deal_b))
    if not common:
        return {
            "candidate": candidate_policy,
            "baseline": baseline_policy,
            "deals": 0,
            "metrics": {},
            "breakdown": {},
            "gen_next_focus": [],
        }

    def _paired_stat(getter) -> dict[str, Any]:
        vals_c = [float(np.mean([getter(s) for s in by_deal_c[d]])) for d in common]
        vals_b = [float(np.mean([getter(s) for s in by_deal_b[d]])) for d in common]
        diffs = [c - b for c, b in zip(vals_c, vals_b)]
        mean_c = float(np.mean(vals_c))
        mean_b = float(np.mean(vals_b))
        mean_d = float(np.mean(diffs))
        sd = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
        se = sd / math.sqrt(len(diffs))
        ci95 = 1.96 * se
        z = (mean_d / se) if se > 1e-12 else 0.0
        return {
            "candidate": round(mean_c, 4),
            "baseline": round(mean_b, 4),
            "diff": round(mean_d, 4),
            "ci95": round(ci95, 4),
            "z": round(z, 2),
            "significant": abs(mean_d) > ci95 and len(common) >= 20,
        }

    def _seat_metric(s: dict, key: str) -> float:
        if key in ("won", "self_draw", "flush", "big_win", "blowup", "unready_end"):
            return 1.0 if s.get(key) else 0.0
        return float(s.get(key, 0.0))

    metrics_out = {
        k: _paired_stat(lambda s, kk=k: _seat_metric(s, kk))
        for k in metric_keys
    }

    breakdown_out: dict[str, Any] = {}
    if has_breakdown:
        for bk in breakdown_keys:
            row = _paired_stat(
                lambda s, kk=bk: float((s.get("score_breakdown") or {}).get(kk, 0.0))
            )
            row["label"] = _BREAKDOWN_LABELS[bk]
            breakdown_out[bk] = row

    # Actionable triage: rank candidate's worst loss sources and any negative paired diffs vs baseline
    focus: list[dict[str, Any]] = []
    if breakdown_out:
        loss_items = [
            (k, v)
            for k, v in breakdown_out.items()
            if k in ("dealin_flush", "dealin_normal", "chajiao", "tax_refund", "opp_selfdraw")
        ]
        loss_items.sort(key=lambda kv: kv[1]["candidate"])  # most negative pts/game first
        for k, v in loss_items[:3]:
            focus.append(
                {
                    "area": k,
                    "label": v["label"],
                    "candidate_pts_per_game": v["candidate"],
                    "diff_vs_baseline": v["diff"],
                    "z": v["z"],
                }
            )
        regressions = [
            (k, v) for k, v in breakdown_out.items() if v["diff"] <= -0.02
        ]
        regressions.sort(key=lambda kv: kv[1]["diff"])
        for k, v in regressions:
            if not any(item["area"] == k for item in focus):
                focus.append(
                    {
                        "area": k,
                        "label": f"{v['label']} (较基线退步)",
                        "candidate_pts_per_game": v["candidate"],
                        "diff_vs_baseline": v["diff"],
                        "z": v["z"],
                    }
                )

    return {
        "candidate": candidate_policy,
        "baseline": baseline_policy,
        "deals": len(common),
        "has_score_breakdown": has_breakdown,
        "metrics": metrics_out,
        "breakdown": breakdown_out,
        "gen_next_focus": focus,
    }


def evaluate_promotion_decision(
    *,
    neural_score: float | None = None,
    neural_ci95: float | None = None,
    neural_passed: bool | None = None,
    neural_deals: int | None = None,
    min_neural_deals: int = 20,
    arena_vs_champ: dict[str, Any] | None = None,
    arena_vs_assistant: dict[str, Any] | None = None,
    arena_vs_v9: dict[str, Any] | None = None,
    champ_vs_assistant: dict[str, Any] | None = None,
    champ_vs_v9: dict[str, Any] | None = None,
    cand_stats: dict[str, Any] | None = None,
    champ_stats: dict[str, Any] | None = None,
    min_neural_lcb: float = 0.0,
    min_arena_diff: float = -0.02,
    min_paired_deals: int = 20,
    require_arena_sig: bool = False,
    max_anchor_regression: float = 0.10,
    max_blowup_regression: float = 0.010,
) -> tuple[bool, list[str]]:
    """Decide monotonic promotion with fail-closed integrity and split Tier 1 / Tier 2 duties.

    - Fail-closed: if NO valid gate checks ran, or any provided gate has insufficient sample size,
      returns `False`.
    - Preserves prior Tier 1 failure: if `neural_passed is False`, promotion is unconditionally
      rejected even if `neural_score - neural_ci95 > 0` under a looser default threshold.
    """
    reasons: list[str] = []
    passed = True
    checked_any = False

    if neural_passed is False:
        checked_any = True
        passed = False
        sc_txt = (
            f"{neural_score:+.4f} ±{neural_ci95:.4f}"
            if (neural_score is not None and neural_ci95 is not None)
            else "recorded"
        )
        reasons.append(f"FAIL neural gate (preserved Tier 1 verdict): {sc_txt} did not pass original threshold")
    elif neural_score is not None and neural_ci95 is not None:
        checked_any = True
        if neural_deals is not None and neural_deals < min_neural_deals:
            passed = False
            reasons.append(f"FAIL neural sample size: {neural_deals} deals < min {min_neural_deals}")
        else:
            lcb = neural_score - neural_ci95
            if lcb > min_neural_lcb:
                reasons.append(
                    f"PASS neural gate: {neural_score:+.4f} ±{neural_ci95:.4f} (LCB={lcb:+.4f} > {min_neural_lcb:+.4f})"
                )
            else:
                passed = False
                reasons.append(
                    f"FAIL neural gate: {neural_score:+.4f} ±{neural_ci95:.4f} (LCB={lcb:+.4f} <= {min_neural_lcb:+.4f})"
                )

    if arena_vs_champ is not None:
        checked_any = True
        deals_c = int(arena_vs_champ.get("deals", 0))
        if deals_c < min_paired_deals:
            passed = False
            reasons.append(f"FAIL arena vs champ sample size: {deals_c} paired deals < min {min_paired_deals}")
        else:
            diff = float(arena_vs_champ["diff"])
            ci = float(arena_vs_champ["ci95"])
            if require_arena_sig:
                if diff >= max(0.05, min_arena_diff) and diff > ci:
                    reasons.append(f"PASS arena strict gate: {diff:+.4f} ±{ci:.4f} (significant)")
                else:
                    passed = False
                    reasons.append(
                        f"FAIL arena strict gate: {diff:+.4f} ±{ci:.4f} (need significant >= {max(0.05, min_arena_diff):+.2f})"
                    )
            else:
                sig_loss = diff < 0.0 and abs(diff) > ci
                if diff >= min_arena_diff and not sig_loss:
                    reasons.append(f"PASS arena non-regression vs champ: {diff:+.4f} ±{ci:.4f} (>= {min_arena_diff:+.2f})")
                else:
                    passed = False
                    reasons.append(
                        f"FAIL arena non-regression vs champ: {diff:+.4f} ±{ci:.4f} (need >= {min_arena_diff:+.2f}, no sig loss)"
                    )

    if arena_vs_assistant is not None and arena_vs_assistant.get("deals", 0) > 0:
        checked_any = True
        diff = float(arena_vs_assistant["diff"])
        ci = float(arena_vs_assistant["ci95"])
        sig_loss = diff < 0.0 and abs(diff) > ci
        reg_fail = False
        reg_note = ""
        if champ_vs_assistant and champ_vs_assistant.get("deals", 0) > 0:
            cdiff = float(champ_vs_assistant["diff"])
            if diff < cdiff - max_anchor_regression:
                reg_fail = True
                reg_note = f" (regressed vs champ {cdiff:+.4f} by {diff - cdiff:+.4f})"
        if not sig_loss and not reg_fail:
            reasons.append(f"PASS assistant_det guardrail: {diff:+.4f} ±{ci:.4f}")
        else:
            passed = False
            reasons.append(f"FAIL assistant_det guardrail: {diff:+.4f} ±{ci:.4f}{reg_note}")

    if arena_vs_v9 is not None and arena_vs_v9.get("deals", 0) > 0:
        checked_any = True
        diff = float(arena_vs_v9["diff"])
        ci = float(arena_vs_v9["ci95"])
        reg_fail = False
        reg_note = ""
        if champ_vs_v9 and champ_vs_v9.get("deals", 0) > 0:
            cdiff = float(champ_vs_v9["diff"])
            if diff < cdiff - max_anchor_regression:
                reg_fail = True
                reg_note = f" (regressed vs champ {cdiff:+.4f} by {diff - cdiff:+.4f})"
        if diff > 0.0 and not reg_fail:
            reasons.append(f"PASS v9 anchor guardrail: {diff:+.4f} ±{ci:.4f}")
        else:
            passed = False
            reasons.append(f"FAIL v9 anchor guardrail: {diff:+.4f} ±{ci:.4f}{reg_note}")

    if cand_stats and champ_stats and "blowup_rate" in cand_stats and "blowup_rate" in champ_stats:
        checked_any = True
        delta_bu = float(cand_stats["blowup_rate"]) - float(champ_stats["blowup_rate"])
        if delta_bu <= max_blowup_regression:
            reasons.append(f"PASS defense guardrail: blowup delta {delta_bu:+.4f} <= {max_blowup_regression:+.4f}")
        else:
            passed = False
            reasons.append(f"FAIL defense guardrail: blowup delta {delta_bu:+.4f} > {max_blowup_regression:+.4f}")

    if not checked_any:
        passed = False
        reasons.append("FAIL integrity: no valid promotion gate evidence provided")

    return passed, reasons


def _cmd_neural(args: argparse.Namespace) -> None:
    from engine.config import active_rule_config
    from policies.tile_seq_policy import load_tile_seq_model
    from tools.train_v7_ppo import _amp_settings, _evaluate_paired_vs_anchor, _select_device

    device = _select_device(args.device)
    use_amp, amp_dtype = _amp_settings(device, args.no_amp)
    cfg = active_rule_config()
    if args.max_fan is not None or args.self_draw_mode is not None:
        if args.registry and args.gen_id:
            raise ValueError("Custom --max-fan/--self-draw-mode is analysis-only and cannot write formal registry entries")
        from dataclasses import replace

        cfg = replace(
            cfg,
            max_fan=args.max_fan if args.max_fan is not None else cfg.max_fan,
            self_draw_mode=args.self_draw_mode if args.self_draw_mode is not None else cfg.self_draw_mode,
        )

    cand_sha = file_sha256(args.candidate)
    champ_sha = file_sha256(args.champion)

    reg_init = load_registry(args.registry) if args.registry else None
    parent_champ_id = reg_init.get("current_champion") if reg_init else None
    if args.registry and args.gen_id:
        if not cand_sha or champ_sha != _champion_hash(reg_init, parent_champ_id):
            raise ValueError("Tier 1 requires the registered champion and readable candidate weights")
        if any(g.get("gen_id") == args.gen_id for g in reg_init["generations"]):
            raise ValueError("Tier 1 generation already exists. Use a new --gen-id.")
    seed_start, reused = choose_fresh_seed_start(
        reg_init,
        args.seed_start,
        span=args.deals,
        gen_id=args.gen_id,
        base=NEURAL_SEED_BASE,
        stride=NEURAL_SEED_STRIDE,
        key="neural_seed_start",
        range_key="neural_seed_range",
    )
    if reused:
        if args.registry and args.gen_id:
            raise ValueError("Tier 1 seeds overlap a previous generation")
        print(
            f"[WARN] neural seed range [{seed_start}, {seed_start + args.deals - 1}] overlaps an earlier generation!",
            flush=True,
        )

    cand, cand_meta = load_tile_seq_model(args.candidate, device)
    champ, _ = load_tile_seq_model(args.champion, device)

    res = _evaluate_paired_vs_anchor(
        learner=cand,
        anchor=champ,
        num_deals=args.deals,
        eval_envs=args.num_envs,
        seed_start=seed_start,
        cfg=cfg,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
    )
    if res["deals"] != args.deals or res["games"] != 4 * args.deals:
        raise ValueError("Incomplete Tier 1 rotations")
    neural_ok, reasons = evaluate_promotion_decision(
        neural_score=res["score_vs_sl"],
        neural_ci95=res["ci95"],
        neural_deals=res["deals"],
        min_neural_deals=args.min_deals,
        min_neural_lcb=args.min_lcb,
    )
    print(
        f"[Tier 1 Neural Gate] {args.candidate.name} vs {args.champion.name} | "
        f"seed=[{seed_start}..{seed_start + args.deals - 1}] | "
        f"{res['deals']} deals ({res['games']} games, {res['elapsed_sec']}s) | "
        f"score={res['score_vs_sl']:+.4f} ±{res['ci95']:.4f} | TIER1_PASS={neural_ok}"
    )
    for r in reasons:
        print("  -", r)

    rule_meta = _rule_config_dict(cfg)
    git_rev = _git_head_commit()
    report_payload: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": git_rev,
        "gen_id": args.gen_id,
        "candidate": str(args.candidate),
        "candidate_sha256": cand_sha,
        "candidate_update": cand_meta.get("update"),
        "candidate_source": (cand_meta.get("eval_metrics") or {}).get("source", "raw"),
        "champion": str(args.champion),
        "champion_sha256": champ_sha,
        "parent_champion_id": parent_champ_id,
        "rule_config": rule_meta,
        "seed_start": seed_start,
        "seed_range": [seed_start, seed_start + args.deals - 1],
        "min_lcb": args.min_lcb,
        "result": res,
        "passed": neural_ok,
        "reasons": reasons,
    }
    if getattr(args, "out", None) is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved neural evaluation report: {args.out}")

    if args.registry and args.gen_id:
        with registry_lock(args.registry):
            reg = load_registry(args.registry)
            if any(g.get("gen_id") == args.gen_id for g in reg["generations"]):
                raise ValueError("Tier 1 generation already exists. Use a new --gen-id.")
            if (champ_sha != _champion_hash(reg, parent_champ_id)
                    or file_sha256(args.champion) != champ_sha or file_sha256(args.candidate) != cand_sha):
                raise ValueError("Tier 1 weights changed during evaluation")
            _, overlap = choose_fresh_seed_start(reg, seed_start, span=args.deals, key="neural_seed_start")
            if overlap:
                raise ValueError("Tier 1 seeds already used by a concurrent evaluation")
            patch: dict[str, Any] = {
                "timestamp": report_payload["timestamp"],
                "git_commit": git_rev,
                "rule_config": rule_meta,
                "checkpoint": str(args.candidate),
                "candidate_sha256": cand_sha,
                "parent_champion": str(args.champion),
                "parent_champion_id": parent_champ_id,
                "champion_sha256": champ_sha,
                "checkpoint_update": cand_meta.get("update"),
                "neural_seed_start": seed_start,
                "neural_seed_range": [seed_start, seed_start + args.deals - 1],
                "neural_min_lcb": args.min_lcb,
                "neural_gate": res,
                "neural_passed": neural_ok,
                "neural_gate_reasons": reasons,
            }
            if args.promote_without_arena:
                patch["promoted"] = neural_ok
                patch["gate_reasons"] = reasons
            else:
                patch["promoted"] = False
            upsert_generation(reg, args.gen_id, patch)
            if args.promote_without_arena and neural_ok:
                reg["current_champion"] = args.gen_id
            save_registry(args.registry, reg)
            status_note = (
                f"PROMOTED (bypass arena) -> current_champion={reg['current_champion']}"
                if (args.promote_without_arena and neural_ok)
                else f"recorded Tier 1 (current_champion unchanged: {reg['current_champion']}; run `arena --gen-id {args.gen_id}` to finalize)"
            )
            print(f"Updated registry: {args.registry} | {status_note}")


def _cmd_arena(args: argparse.Namespace) -> None:
    reg_pre = load_registry(args.registry) if args.registry else None
    pre_champion_id = reg_pre.get("current_champion") if reg_pre else None

    arena_json = args.arena_json
    formal = bool(args.registry and args.gen_id)
    if arena_json is None:
        seed_start, reused = choose_fresh_seed_start(
            reg_pre,
            args.seed_start,
            span=args.deals,
            gen_id=args.gen_id,
            base=ARENA_SEED_BASE,
            stride=ARENA_SEED_STRIDE,
            key="arena_seed_start",
            range_key="arena_seed_range",
        )
        if reused:
            print(
                f"[WARN] arena seed range [{seed_start}, {seed_start + args.deals - 1}] overlaps an earlier generation! "
                "Omit --seed-start to auto-rotate fresh promotion deals.",
                flush=True,
            )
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
            str(seed_start),
            "--workers",
            str(args.workers),
            "--no-s4",
            "--out",
            str(args.out),
        ]
        subprocess.run(cmd, check=True)
        arena_json = args.out

    data = json.loads(arena_json.read_text(encoding="utf-8"))
    games = data.get("games") if isinstance(data, dict) else []
    if not isinstance(games, list):
        games = []

    comp = validate_arena_payload(
        data if isinstance(data, dict) else {},
        candidate_policy=args.candidate_policy,
        champion_policy=args.champion_policy,
        min_deals=args.min_deals,
        min_paired_deals=args.min_paired_deals,
        require_full_rotation=formal or args.require_full_rotation,
    )
    # Always record the ACTUAL seed bounds from the arena JSON (never invent a new seed for imported JSON)
    actual_seed_min = comp["seed_min"]
    actual_seed_max = comp["seed_max"]

    cand_stats = summarize_arena_policy(games, args.candidate_policy)
    champ_stats = summarize_arena_policy(games, args.champion_policy)
    vs_champ = paired_margin_from_arena(games, args.candidate_policy, args.champion_policy)
    vs_asst = paired_margin_from_arena(games, args.candidate_policy, "assistant_det")
    vs_v9 = paired_margin_from_arena(games, args.candidate_policy, "v9_flush_push_cal_det")
    champ_vs_asst = paired_margin_from_arena(games, args.champion_policy, "assistant_det")
    champ_vs_v9 = paired_margin_from_arena(games, args.champion_policy, "v9_flush_push_cal_det")

    json_hashes = (data.get("checkpoint_sha256") or {}) if isinstance(data, dict) else {}
    json_cand_sha = json_hashes.get(args.candidate_policy)
    json_champ_sha = json_hashes.get(args.champion_policy)

    def _evaluate_against_registry(reg: dict[str, Any] | None) -> tuple[bool, list[str]]:
        extra_failures: list[str] = list(comp["errors"])
        existing = (
            next((g for g in reg["generations"] if g.get("gen_id") == args.gen_id), None)
            if reg and args.gen_id else None
        )
        if formal:
            assert reg is not None
            if comp["unique_deals"] != args.deals or len(games) != args.deals * 4:
                extra_failures.append(f"FAIL completeness: expected {args.deals} deals with four rotations")
            if args.seed_start is not None and actual_seed_min != args.seed_start:
                extra_failures.append("FAIL completeness: seed_start does not match request")
            anchors = {"assistant_det", "v9_flush_push_cal_det"}
            required = anchors | {args.candidate_policy, args.champion_policy}
            if len(required) != 4 or set(comp.get("policies_seen", [])) != required:
                extra_failures.append("FAIL completeness: expected candidate, champion and both rule anchors")
            for name, margin in (("candidate/assistant", vs_asst), ("candidate/v9", vs_v9),
                                 ("champion/assistant", champ_vs_asst), ("champion/v9", champ_vs_v9)):
                if margin["deals"] < max(1, args.min_paired_deals):
                    extra_failures.append(f"FAIL completeness: insufficient paired deals for {name}")

            from engine.config import active_rule_config

            std_rule = _rule_config_dict(active_rule_config())
            rep_rule = data.get("rule_config") if isinstance(data, dict) else None
            t2_canon, t2_err = _validate_rule_config(rep_rule, std_rule, label="Tier 2 arena")
            if t2_err is not None:
                extra_failures.append(t2_err)
            evidence = existing or {}
            if evidence.get("neural_gate"):
                t1_rule = evidence.get("rule_config")
                t1_canon, t1_err = _validate_rule_config(t1_rule, std_rule, label="Tier 1 neural")
                if t1_err is not None:
                    extra_failures.append(t1_err)
                if isinstance(t1_rule, dict) and isinstance(rep_rule, dict) and t1_rule != rep_rule:
                    extra_failures.append(
                        f"FAIL rule_config: Tier 1 ({t1_canon or t1_rule}) != Tier 2 arena ({t2_canon or rep_rule})"
                    )
            parent_id = evidence.get("parent_champion_id")
            if args.allow_arena_only and not evidence.get("neural_gate"):
                parent_id = pre_champion_id
            try:
                champion_sha = _champion_hash(reg, parent_id)
            except ValueError as exc:
                extra_failures.append(f"FAIL champion: {exc}")
                champion_sha = None
            candidate_path = args.candidate_ckpt or evidence.get("checkpoint")
            candidate_sha = file_sha256(candidate_path)
            if not candidate_sha or json_cand_sha != candidate_sha:
                extra_failures.append("FAIL provenance: report must match readable candidate weights")
            if not champion_sha or json_champ_sha != champion_sha:
                extra_failures.append("FAIL provenance: report must match registered champion weights")
            if args.champion_ckpt and file_sha256(args.champion_ckpt) != champion_sha:
                extra_failures.append("FAIL provenance: --champion-ckpt is not the registered champion")
            if evidence.get("neural_gate") and (
                evidence.get("candidate_sha256") != candidate_sha or evidence.get("champion_sha256") != champion_sha
            ):
                extra_failures.append("FAIL provenance: weights differ from Tier 1")
            if existing and existing.get("promoted"):
                extra_failures.append("FAIL immutability: generation already promoted")

        # Use actual seed bounds. Historical replay cannot elect a champion.
        if reg and actual_seed_min is not None and actual_seed_max is not None:
            other_ivs = _extract_seed_intervals(
                reg,
                exclude_gen_id=args.gen_id,
                start_key="arena_seed_start",
                range_key="arena_seed_range",
                default_span=max(1, comp["unique_deals"]),
            )
            for b_lo, b_hi, b_gid in other_ivs:
                if intervals_overlap(int(actual_seed_min), int(actual_seed_max), b_lo, b_hi):
                    extra_failures.append(
                        f"FAIL seed isolation: arena seeds [{actual_seed_min}..{actual_seed_max}] "
                        f"overlap '{b_gid}' [{b_lo}..{b_hi}]"
                    )
                    break

        # Preserve the Tier 1 verdict and threshold.
        neural_score = None
        neural_ci95 = None
        neural_passed = None
        neural_deals = None
        neural_min_lcb = 0.0
        if reg and args.gen_id:
            if existing and isinstance(existing.get("neural_gate"), dict):
                ng = existing["neural_gate"]
                neural_score = float(ng["score_vs_sl"])
                neural_ci95 = float(ng["ci95"])
                neural_deals = int(ng.get("deals", 0)) if ng.get("deals") is not None else None
                neural_min_lcb = float(existing.get("neural_min_lcb", 0.0))
                neural_passed = existing.get("neural_passed") is True
                if not neural_deals or ng.get("games") != neural_deals * 4:
                    extra_failures.append("FAIL Tier 1: missing or incomplete rotations")
            elif not args.allow_arena_only:
                extra_failures.append(
                    f"FAIL Tier 1 prerequisite: no `neural_gate` found in registry for gen_id='{args.gen_id}' "
                    "(run `promote_v7_gen.py neural --gen-id ...` first, or pass --allow-arena-only)"
                )

        gate_ok, reasons = evaluate_promotion_decision(
            neural_score=neural_score,
            neural_ci95=neural_ci95,
            neural_passed=neural_passed,
            neural_deals=neural_deals,
            min_neural_lcb=neural_min_lcb,
            arena_vs_champ=vs_champ,
            arena_vs_assistant=vs_asst if vs_asst.get("deals", 0) > 0 else None,
            arena_vs_v9=vs_v9 if vs_v9.get("deals", 0) > 0 else None,
            champ_vs_assistant=champ_vs_asst if champ_vs_asst.get("deals", 0) > 0 else None,
            champ_vs_v9=champ_vs_v9 if champ_vs_v9.get("deals", 0) > 0 else None,
            cand_stats=cand_stats if cand_stats.get("n", 0) > 0 else None,
            champ_stats=champ_stats if champ_stats.get("n", 0) > 0 else None,
            min_arena_diff=args.min_diff,
            min_paired_deals=args.min_paired_deals,
            require_arena_sig=args.require_arena_sig,
            max_anchor_regression=args.max_anchor_regression,
            max_blowup_regression=args.max_blowup_regression,
        )
        all_reasons = extra_failures + reasons
        final_ok = gate_ok and len(extra_failures) == 0
        return final_ok, all_reasons

    if args.registry and args.gen_id:
        with registry_lock(args.registry):
            reg = load_registry(args.registry)
            promoted, reasons = _evaluate_against_registry(reg)
            existing = next((g for g in reg.get("generations", []) if g.get("gen_id") == args.gen_id), None)
            if promoted or (existing and not existing.get("promoted")):
                patch = {
                    "arena_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "arena_json": str(arena_json),
                    "arena_games": len(games),
                    "arena_deals": comp["unique_deals"],
                    "arena_seed_start": actual_seed_min,
                    "arena_seed_range": (
                        [int(actual_seed_min), int(actual_seed_max)]
                        if (actual_seed_min is not None and actual_seed_max is not None)
                        else None
                    ),
                    "candidate_stats": cand_stats,
                    "paired_vs_champion": vs_champ,
                    "paired_vs_assistant_det": vs_asst,
                    "paired_vs_v9": vs_v9,
                    "promoted": promoted,
                    "gate_reasons": reasons,
                }
                if promoted:
                    patch.update(
                        candidate_sha256=json_cand_sha, champion_sha256=json_champ_sha,
                        checkpoint=str(args.candidate_ckpt or existing["checkpoint"]),
                        parent_champion_id=reg["current_champion"],
                    )
                    reg["current_champion"] = args.gen_id
                else:
                    # Keep the original Tier 1 identity and verdict intact across failed retries.
                    existing.setdefault("arena_failures", []).append({
                        "timestamp": patch["arena_timestamp"], "arena_json": str(arena_json),
                        "candidate_sha256": json_cand_sha, "champion_sha256": json_champ_sha,
                        "seed_range": patch["arena_seed_range"], "reasons": reasons,
                    })
                upsert_generation(reg, args.gen_id, patch)
                save_registry(args.registry, reg)
            cur_champ_out = reg.get("current_champion")
    else:
        promoted, reasons = _evaluate_against_registry(None)
        cur_champ_out = None

    print(
        f"[Tier 2 Arena Gate] {arena_json.name} ({len(games)} games, {comp['unique_deals']} deals, "
        f"seeds=[{actual_seed_min}..{actual_seed_max}])"
    )
    print(f"  candidate ({args.candidate_policy}): {cand_stats}")
    print(f"  champion  ({args.champion_policy}): {champ_stats}")
    print(f"  paired vs champion     : {vs_champ}")
    print(f"  paired vs assistant_det: {vs_asst}")
    print(f"  paired vs v9           : {vs_v9}")
    print(f"  PROMOTE={promoted}")
    for r in reasons:
        print("  -", r)
    if args.registry and args.gen_id:
        print(f"Registry: {args.registry} (current_champion={cur_champ_out})")


def _cmd_diagnose(args: argparse.Namespace) -> None:
    data = json.loads(args.arena_json.read_text(encoding="utf-8"))
    games = data.get("games", [])
    report = diagnose_arena_losses(games, args.target, top_worst=args.top_worst)
    print(f"=== Loss Diagnostic: {args.target} ({report['total_seats']} seats) ===")
    print("Overall:", report["overall"])
    print(
        f"Negative games: {report['negative_seats']} ({report['negative_total_pts']:+.1f} pts), "
        f"blowups(<= -6): {report['blowup_seats']}"
    )
    if "event_breakdown_per_game" in report:
        print("Exact per-game event breakdown:", report["event_breakdown_per_game"])
    print("Loss buckets:")
    for k, b in report["loss_buckets"].items():
        print(
            f"  - {k:20s} ({b['desc']}): count={b['count']:4d} | pts={b['pts']:+7.1f} | "
            f"share={b['share_of_neg_pts']*100:5.1f}%"
        )
    print(f"Top {len(report['worst_cases'])} worst seats:")
    for w in report["worst_cases"]:
        print(
            f"  seed={w['seed']} dealer={w['dealer']} seat={w['seat']} sc={w['score']:+.0f} "
            f"bucket={w['bucket']} dealt_in={w['dealt_in']} opp_flush={w['opp_flush']}"
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def _cmd_compare(args: argparse.Namespace) -> None:
    data = json.loads(args.arena_json.read_text(encoding="utf-8"))
    games = data.get("games", [])
    rep = compare_arena_policies(games, args.candidate, args.baseline)
    print(
        f"=== Paired Generational Compare: {args.candidate} vs {args.baseline} "
        f"({rep['deals']} paired deals) ==="
    )
    for k, m in rep["metrics"].items():
        sig = " *" if m["significant"] else ""
        print(
            f"  {k:18s}: cand={m['candidate']:+8.4f} | base={m['baseline']:+8.4f} | "
            f"diff={m['diff']:+8.4f} ±{m['ci95']:.4f} (z={m['z']:+5.2f}){sig}"
        )
    if rep["breakdown"]:
        print("\nExact Score Breakdown Attribution (pts/game, sums to exact score diff):")
        diff_sum = 0.0
        for k, b in rep["breakdown"].items():
            diff_sum += float(b["diff"])
            sig = " *" if b["significant"] else ""
            print(
                f"  {k:15s} ({b['label']:8s}): cand={b['candidate']:+7.4f} | base={b['baseline']:+7.4f} | "
                f"diff={b['diff']:+7.4f} ±{b['ci95']:.4f} (z={b['z']:+5.2f}){sig}"
            )
        print(f"  {'SUM':15s}           : diff_sum={diff_sum:+.4f} vs score_diff={rep['metrics']['score']['diff']:+.4f}")
    if rep["gen_next_focus"]:
        print("\nTop Gen-Next Optimization Focus Areas:")
        for item in rep["gen_next_focus"]:
            print(
                f"  - {item['area']:15s} ({item['label']}): cand={item['candidate_pts_per_game']:+.4f} pts/g | "
                f"vs_base={item['diff_vs_baseline']:+.4f} (z={item['z']:+.2f})"
            )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")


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


def _cmd_sync_registry(args: argparse.Namespace) -> None:
    info = sync_registry_from_base(args.registry, args.base)
    print(
        f"[Registry Sync] {args.registry} <= {args.base} | created={info['created']} | "
        f"added_generations={info['added_generations']} | "
        f"updated_ledger_keys={info['updated_ledger_keys']} | total={info['total_generations']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="v7 Generational Promotion Gate & League Registry")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_neu = sub.add_parser("neural", help="Tier 1: Fast RustVecEnv 4-seat paired neural duel (10,000g)")
    p_neu.add_argument("--candidate", type=Path, required=True)
    p_neu.add_argument("--champion", type=Path, required=True)
    p_neu.add_argument("--deals", type=int, default=2500, help="Deals (x4 rotations = 10,000 games)")
    p_neu.add_argument("--min-deals", type=int, default=200, help="Minimum required completed deals")
    p_neu.add_argument("--num-envs", type=int, default=512)
    p_neu.add_argument(
        "--seed-start",
        type=int,
        default=None,
        help="Omit to auto-rotate disjoint seed block from 3,000,000 (stride 100,000)",
    )
    p_neu.add_argument("--min-lcb", type=float, default=0.0, help="Require score - ci95 > min_lcb")
    p_neu.add_argument("--device", type=str, default="auto")
    p_neu.add_argument("--no-amp", action="store_true")
    p_neu.add_argument("--max-fan", type=int, default=None, help="Optional analysis-only max_fan override (e.g. 4)")
    p_neu.add_argument("--self-draw-mode", type=str, choices=["add_di", "add_fan"], default=None)
    p_neu.add_argument("--gen-id", type=str, default=None)
    p_neu.add_argument("--registry", type=Path, default=None)
    p_neu.add_argument("--out", type=Path, default=None, help="Optional JSON file to save full neural duel report")
    p_neu.add_argument(
        "--promote-without-arena",
        action="store_true",
        help="Explicitly allow Tier 1 neural alone to update current_champion (disabled by default)",
    )
    p_neu.set_defaults(func=_cmd_neural)

    p_ar = sub.add_parser("arena", help="Tier 2: Cross-engine 4,800-game anti-regression & final promotion gate")
    p_ar.add_argument("--arena-json", type=Path, default=None, help="Inspect existing arena JSON instead of running")
    p_ar.add_argument("--candidate-ckpt", type=Path, default=None)
    p_ar.add_argument("--champion-ckpt", type=Path, default=None)
    p_ar.add_argument("--candidate-policy", type=str, default="v7_ppo")
    p_ar.add_argument("--champion-policy", type=str, default="v7_sl")
    p_ar.add_argument("--deals", type=int, default=1200, help="Independent deals (x4 = 4,800 games)")
    p_ar.add_argument("--min-deals", type=int, default=200, help="Minimum unique completed deals for promotion")
    p_ar.add_argument("--min-paired-deals", type=int, default=100, help="Minimum paired deals vs champion")
    p_ar.add_argument("--require-full-rotation", action="store_true", help="Check all 4 rotations during analysis (always required for promotion)")
    p_ar.add_argument(
        "--seed-start",
        type=int,
        default=None,
        help="Omit to auto-rotate disjoint seed block from 4,000,000 (stride 100,000); keep 600000 for fixed regression",
    )
    p_ar.add_argument("--workers", type=int, default=8)
    p_ar.add_argument("--min-diff", type=float, default=-0.02, help="Min non-regression margin vs champion in 4-way arena")
    p_ar.add_argument("--require-arena-sig", action="store_true", help="Require pairwise significance inside arena itself")
    p_ar.add_argument("--max-anchor-regression", type=float, default=0.10, help="Max allowed drop vs assistant_det/v9")
    p_ar.add_argument("--max-blowup-regression", type=float, default=0.010)
    p_ar.add_argument(
        "--allow-arena-only",
        action="store_true",
        help="Allow promotion check without a prior Tier 1 neural_gate entry for the same gen_id",
    )
    p_ar.add_argument(
        "--trust-legacy-arena",
        action="store_true",
        help="Legacy reports are analysis-only. Formal promotion always requires both weight hashes.",
    )
    p_ar.add_argument(
        "--allow-reused-seeds",
        action="store_true",
        help="Legacy option for regression analysis. Promotion always requires fresh seeds.",
    )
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

    p_cmp = sub.add_parser(
        "compare",
        help="Side-by-side paired component & score_breakdown attribution diff between two arena policies",
    )
    p_cmp.add_argument("--arena-json", type=Path, required=True)
    p_cmp.add_argument("--candidate", type=str, default="v7_ppo")
    p_cmp.add_argument("--baseline", type=str, default="v7_sl")
    p_cmp.add_argument("--out", type=Path, default=None)
    p_cmp.set_defaults(func=_cmd_compare)

    p_show = sub.add_parser("show", help="Print league registry leaderboard")
    p_show.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    p_show.set_defaults(func=_cmd_show)

    p_sync = sub.add_parser(
        "sync-registry",
        help="Merge missing historical generations & seed_ledger entries from repo registry into a target Drive registry",
    )
    p_sync.add_argument("--registry", type=Path, required=True, help="Target registry path (e.g. on Google Drive)")
    p_sync.add_argument("--base", type=Path, default=DEFAULT_REGISTRY, help="Source repo registry path")
    p_sync.set_defaults(func=_cmd_sync_registry)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
