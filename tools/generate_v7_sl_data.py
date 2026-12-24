"""Generate compact `.npz` supervised-learning shards for `TileSeqNet` (`encoder.v7`).

Runs Tier-1 teacher policies (`v7_winchoice_det`, `v9_flush_push_cal_det`, etc.) in
Python `Game` synced 1:1 in lockstep with `mahjong_rust.RustGame`, recording exact
native `encode_v7` tensors at every non-trivial decision point along with the game's
zero-sum final score for value-head warm-start.

Usage:
    # 30-second smoke test (200 games)
    python tools/generate_v7_sl_data.py --games 200 --shard-games 100 --workers 4 --out outputs/v7_sl_smoke

    # Production SL dataset (30,000 games ~ 4.5M decisions, resumable)
    python tools/generate_v7_sl_data.py --games 30000 --shard-games 500 --workers 8 --resume --out outputs/v7_sl_data_30k
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant.recorder import PublicRecorder
from engine.config import active_rule_config
from engine.game import Game
from engine.tiles import full_wall
from learning.models.tile_seq_net import (
    V7_ACTION_SIZE,
    V7_GLOBAL_DIM,
    V7_NUM_TILES,
    V7_SEQ_LEN,
    V7_SEQ_META_DIM,
    V7_TILE_DIM,
)
from play.session import next_actor
from policies.decision_boundary import choose_policy_action
from policies.tile_seq_policy import engine_action_to_index

_WORKER_TEACHERS: dict[str, object] = {}
_WORKER_CFG = None
_CACHE_MODULES = ("assistant.winner_inference", "assistant.swap_v2", "assistant.swap_v1")


def _release_caches() -> None:
    for name in _CACHE_MODULES:
        mod = sys.modules.get(name)
        if mod is None:
            continue
        for val in list(vars(mod).values()):
            clear = getattr(val, "cache_clear", None)
            if callable(clear):
                try:
                    clear()
                except Exception:
                    pass
    try:
        from assistant.zoo import clear_all_zoo_caches

        clear_all_zoo_caches()
    except Exception:
        pass


def _init_worker(teacher_names: list[str]) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    global _WORKER_TEACHERS, _WORKER_CFG
    _WORKER_CFG = active_rule_config()
    _WORKER_TEACHERS = {}

    from assistant.bot import AssistantPolicy
    from assistant.zoo import load_version, parse_zoo_spec
    from policies.rule_policy import RulePolicy
    from policies.rule_policy_plus import PlusConfig, RulePlusPolicy

    for name in teacher_names:
        if name == "s3_rule":
            _WORKER_TEACHERS[name] = RulePolicy()
        elif name == "s3_plus":
            _WORKER_TEACHERS[name] = RulePlusPolicy(PlusConfig.parse("all"))
        elif name == "assistant_det":
            _WORKER_TEACHERS[name] = AssistantPolicy(stochastic=False, exact_swap_live=False)
        elif name == "assistant_rand":
            _WORKER_TEACHERS[name] = AssistantPolicy(stochastic=True, exact_swap_live=False)
        else:
            parsed = parse_zoo_spec(name)
            if parsed is None:
                raise ValueError(f"Unknown teacher policy: {name}")
            ver, stoch = parsed
            _WORKER_TEACHERS[name] = load_version(ver, stochastic=stoch, exact_swap_live=False)


def _phase_id(rs_game) -> int:
    ph = rs_game.phase
    if ph == "swap_three":
        return 0
    if ph == "declare_void":
        return 1
    # Distinguish play-discard vs play-response via legal_mask (0..26 are discards)
    return 2


def _generate_shard(args: tuple) -> dict:
    shard_idx, seed_start, num_games, teacher_names, keep_forced, out_dir_str = args
    import mahjong_rust

    out_dir = Path(out_dir_str)
    shard_path = out_dir / f"shard_{shard_idx:04d}.npz"
    tmp_path = out_dir / f"shard_{shard_idx:04d}.tmp.npz"
    cfg = _WORKER_CFG

    t0 = time.time()
    rng = random.Random(seed_start * 10007 + shard_idx * 97 + 13)

    tile_list: list[np.ndarray] = []
    glob_list: list[np.ndarray] = []
    seq_t_list: list[np.ndarray] = []
    seq_m_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    act_list: list[int] = []
    score_list: list[float] = []
    phase_list: list[int] = []

    rs_game = mahjong_rust.RustGame(
        base_score=cfg.base_score,
        max_fan=cfg.max_fan,
        self_draw_mode=cfg.self_draw_mode,
        ming_gang_each=cfg.ming_gang_each,
        buji_gang_each=cfg.buji_gang_each,
    )

    total_steps = 0
    for g in range(num_games):
        seed = seed_start + g
        dealer = seed % 4
        lineup = [rng.choice(teacher_names) for _ in range(4)]

        # Deterministic wall & dice shared between Python Game and RustGame
        py_rng_clone = random.Random(seed)
        raw_wall = full_wall()
        py_rng_clone.shuffle(raw_wall)
        raw_wall_indices = [t.index for t in raw_wall]
        dice = (py_rng_clone.randint(1, 6), py_rng_clone.randint(1, 6))

        py_game = Game(seed=seed, dealer=dealer, config=cfg)
        py_game.reset()
        rec = PublicRecorder(py_game)
        rs_game.reset_from_wall(raw_wall_indices, dealer, dice)

        game_sample_start = len(act_list)
        game_actors: list[int] = []

        steps = 0
        while not py_game.state.finished and steps < 1000:
            actor = next_actor(py_game)
            if actor is None:
                break
            legal = py_game.legal_actions(actor)
            pol = _WORKER_TEACHERS[lineup[actor]]
            if hasattr(pol, "choose_from_game"):
                act = pol.choose_from_game(py_game.state, rec, actor, legal)
            else:
                act = choose_policy_action(py_game.state, actor, pol).action

            act_idx = engine_action_to_index(act)

            if keep_forced or len(legal) > 1:
                tile_f, glob_f, seq_t, seq_m, mask_b = rs_game.encode_v7(actor)
                if not mask_b[act_idx]:
                    raise RuntimeError(
                        f"Lockstep legality mismatch at seed={seed} step={steps} actor={actor} act_idx={act_idx}"
                    )
                tile_list.append(np.asarray(tile_f, dtype=np.float16).reshape(V7_NUM_TILES, V7_TILE_DIM))
                glob_list.append(np.asarray(glob_f, dtype=np.float16))
                seq_t_list.append(np.asarray(seq_t, dtype=np.uint8))
                seq_m_list.append(np.asarray(seq_m, dtype=np.float16).reshape(V7_SEQ_LEN, V7_SEQ_META_DIM))
                mask_list.append(np.asarray(mask_b, dtype=np.bool_))
                act_list.append(act_idx)
                game_actors.append(actor)

                # Phase tag for per-phase accuracy diagnostics
                if glob_f[0] > 0.5:
                    ph = 0  # swap_three
                elif glob_f[1] > 0.5:
                    ph = 1  # declare_void
                elif glob_f[2] > 0.5:
                    ph = 2  # play_discard / self-turn
                else:
                    ph = 3  # play_response / rob_kong
                phase_list.append(ph)

            rec.step(actor, act)
            rs_game.step_index(actor, act_idx)
            steps += 1
            total_steps += 1

        final_scores = rs_game.scores
        for a in game_actors:
            score_list.append(float(final_scores[a]))
        assert len(score_list) == len(act_list) and len(score_list) - game_sample_start == len(game_actors)

    n = len(act_list)
    np.savez_compressed(
        tmp_path,
        tile_obs=np.stack(tile_list, axis=0) if n else np.zeros((0, V7_NUM_TILES, V7_TILE_DIM), dtype=np.float16),
        global_obs=np.stack(glob_list, axis=0) if n else np.zeros((0, V7_GLOBAL_DIM), dtype=np.float16),
        seq_tiles=np.stack(seq_t_list, axis=0) if n else np.zeros((0, V7_SEQ_LEN), dtype=np.uint8),
        seq_meta=np.stack(seq_m_list, axis=0) if n else np.zeros((0, V7_SEQ_LEN, V7_SEQ_META_DIM), dtype=np.float16),
        legal_mask=np.stack(mask_list, axis=0) if n else np.zeros((0, V7_ACTION_SIZE), dtype=np.bool_),
        action_idx=np.asarray(act_list, dtype=np.int16),
        final_score=np.asarray(score_list, dtype=np.float32),
        phase_id=np.asarray(phase_list, dtype=np.uint8),
    )
    os.replace(tmp_path, shard_path)
    _release_caches()

    elapsed = time.time() - t0
    size_mb = shard_path.stat().st_size / (1024 * 1024)
    return {
        "shard_idx": shard_idx,
        "file": shard_path.name,
        "seed_start": seed_start,
        "games": num_games,
        "samples": n,
        "steps": total_steps,
        "size_mb": round(size_mb, 2),
        "elapsed_sec": round(elapsed, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate compressed .npz SL shards for TileSeqNet (encoder.v7).")
    parser.add_argument("--games", type=int, default=30000, help="Total number of games to generate")
    parser.add_argument("--shard-games", type=int, default=500, help="Games per .npz shard")
    parser.add_argument("--seed-start", type=int, default=500_000, help="Starting game seed")
    parser.add_argument(
        "--teachers",
        type=str,
        default="v7_winchoice_det,v9_flush_push_cal_det",
        help="Comma-separated teacher policies",
    )
    parser.add_argument(
        "--keep-forced",
        action="store_true",
        help="Also record trivial single-legal-action steps (default: skip them)",
    )
    parser.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 4) - 1))
    parser.add_argument("--resume", action="store_true", help="Skip shards already completed in manifest")
    parser.add_argument("--out", type=Path, default=Path("outputs/v7_sl_data_30k"))
    args = parser.parse_args()

    # Verify mahjong_rust is importable before launching workers
    import mahjong_rust

    assert mahjong_rust.v7_dims() == (
        V7_NUM_TILES,
        V7_TILE_DIM,
        V7_GLOBAL_DIM,
        V7_SEQ_LEN,
        V7_SEQ_META_DIM,
        V7_ACTION_SIZE,
    )

    teacher_names = [x.strip() for x in args.teachers.split(",") if x.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"

    existing: dict[int, dict] = {}
    if args.resume and manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        for sh in old.get("shards", []):
            if (args.out / sh["file"]).is_file():
                existing[int(sh["shard_idx"])] = sh

    tasks = []
    num_shards = (args.games + args.shard_games - 1) // args.shard_games
    for s_idx in range(num_shards):
        if s_idx in existing:
            continue
        s_seed = args.seed_start + s_idx * args.shard_games
        s_games = min(args.shard_games, args.games - s_idx * args.shard_games)
        tasks.append((s_idx, s_seed, s_games, teacher_names, args.keep_forced, str(args.out)))

    print(
        f"v7 SL data gen: teachers={teacher_names} | total_games={args.games} ({num_shards} shards) | "
        f"resumed={len(existing)} | pending={len(tasks)} | workers={args.workers}",
        flush=True,
    )

    t0 = time.time()
    completed = dict(existing)

    def _save_manifest() -> None:
        shards_sorted = [completed[k] for k in sorted(completed.keys())]
        payload = {
            "version": "v7_sl_npz_v1",
            "teachers": teacher_names,
            "seed_start": args.seed_start,
            "total_games": sum(s["games"] for s in shards_sorted),
            "total_samples": sum(s["samples"] for s in shards_sorted),
            "total_size_mb": round(sum(s["size_mb"] for s in shards_sorted), 2),
            "v7_dims": list(mahjong_rust.v7_dims()),
            "shards": shards_sorted,
        }
        tmp = manifest_path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, manifest_path)

    if tasks:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(teacher_names,),
        ) as ex:
            done_now = 0
            for res in ex.map(_generate_shard, tasks):
                completed[res["shard_idx"]] = res
                done_now += 1
                _save_manifest()
                elapsed = time.time() - t0
                rate_s = done_now / max(1e-6, elapsed)
                eta = (len(tasks) - done_now) / max(1e-6, rate_s)
                tot_samples = sum(s["samples"] for s in completed.values())
                tot_mb = sum(s["size_mb"] for s in completed.values())
                print(
                    f"  [shard {res['shard_idx']:04d} | {len(completed)}/{num_shards}] "
                    f"+{res['samples']:,} samples ({res['size_mb']:.1f} MB, {res['elapsed_sec']:.1f}s) | "
                    f"total={tot_samples:,} ({tot_mb:.1f} MB) | ETA ~{eta:.0f}s",
                    flush=True,
                )
    else:
        _save_manifest()

    tot_games = sum(s["games"] for s in completed.values())
    tot_samples = sum(s["samples"] for s in completed.values())
    tot_mb = sum(s["size_mb"] for s in completed.values())
    print(
        f"\nDone: {tot_games:,} games, {tot_samples:,} samples, {tot_mb:.1f} MB -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
