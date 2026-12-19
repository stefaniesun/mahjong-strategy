"""Vectorized GPU-batched Self-Play PPO trainer for `TileSeqNet` (`encoder.v7`).

Uses `mahjong_rust.RustVecEnv` (256-512 parallel tables in Rust) + batched GPU
inference (`TileSeqNet`) for high-throughput million-game self-play RL:
- Zero Python `engine/` overhead during rollouts.
- Complete-game trajectories with exact zero-sum final scores (`score / 10.0`).
- Historical snapshot opponent pool + frozen SL anchor (at most 2 batched GPU
  forward passes per step: learner seats + opponent seats; 1 pass in pure 4-seat self-play).
- Low entropy (`0.001`) + relaxed KL penalty (`0.01`) so RL can push past teacher ceilings.
- Fast built-in 4-seat-rotated paired evaluation in `RustVecEnv` vs frozen SL anchor.

Usage:
    # Quick smoke test (CPU or GPU)
    python tools/train_v7_ppo.py --init outputs/v7_sl_smoke_run/best_v7_sl.pt --num-envs 32 --games-per-update 64 --updates 5 --eval-deals 16 --out outputs/v7_ppo_smoke

    # Production GPU self-play run (Colab L4/T4/A100: ~1M games over 2000 updates x 512 games)
    python tools/train_v7_ppo.py --init outputs/v7_sl_run1/best_v7_sl.pt --num-envs 256 --games-per-update 512 --updates 2000 --eval-every 25 --eval-deals 250 --resume --out outputs/v7_ppo_run1
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.config import active_rule_config
from learning.models.tile_seq_net import (
    V7_ACTION_SIZE,
    V7_GLOBAL_DIM,
    V7_NUM_TILES,
    V7_SEQ_LEN,
    V7_SEQ_META_DIM,
    V7_TILE_DIM,
    TileSeqNet,
)
from policies.tile_seq_policy import load_tile_seq_model


def _select_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _amp_settings(device: torch.device, no_amp: bool) -> tuple[bool, torch.dtype | None]:
    if no_amp or device.type != "cuda":
        return False, None
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def _unpack_v7_batch(
    n: int,
    tile_f,
    glob_f,
    seq_t,
    seq_m,
    mask_b,
):
    tile_np = np.asarray(tile_f, dtype=np.float32).reshape(n, V7_NUM_TILES, V7_TILE_DIM)
    glob_np = np.asarray(glob_f, dtype=np.float32).reshape(n, V7_GLOBAL_DIM)
    seq_t_np = np.asarray(seq_t, dtype=np.int64).reshape(n, V7_SEQ_LEN)
    seq_m_np = np.asarray(seq_m, dtype=np.float32).reshape(n, V7_SEQ_LEN, V7_SEQ_META_DIM)
    mask_np = np.asarray(mask_b, dtype=np.bool_).reshape(n, V7_ACTION_SIZE)
    return tile_np, glob_np, seq_t_np, seq_m_np, mask_np


@torch.no_grad()
def _batch_infer(
    model: TileSeqNet,
    tile_np: np.ndarray,
    glob_np: np.ndarray,
    seq_t_np: np.ndarray,
    seq_m_np: np.ndarray,
    mask_np: np.ndarray,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype | None,
    greedy: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one batched forward pass; returns `(actions_int, logp_f32, value_f32)` on CPU."""
    tile_t = torch.from_numpy(tile_np).to(device, non_blocking=True)
    glob_t = torch.from_numpy(glob_np).to(device, non_blocking=True)
    seq_tt = torch.from_numpy(seq_t_np).to(device, non_blocking=True)
    seq_mt = torch.from_numpy(seq_m_np).to(device, non_blocking=True)
    mask_t = torch.from_numpy(mask_np).to(device, non_blocking=True)

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        out = model(tile_t, glob_t, seq_tt, seq_mt, legal_mask=mask_t)
    logits = out.policy_logits.float()
    values = out.value.float()

    log_probs = F.log_softmax(logits, dim=-1)
    if greedy:
        actions = logits.argmax(dim=-1)
    else:
        probs = log_probs.exp()
        actions = torch.multinomial(probs, num_samples=1).squeeze(-1)
    chosen_logp = log_probs.gather(1, actions.unsqueeze(-1)).squeeze(-1)
    return (
        actions.cpu().numpy().astype(np.int64),
        chosen_logp.cpu().numpy().astype(np.float32),
        values.cpu().numpy().astype(np.float32),
    )


def _compute_gae_for_trajectory(
    values: list[float],
    final_reward: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-episode zero-intermediate-reward GAE with terminal reward at final step."""
    t_len = len(values)
    adv = np.zeros(t_len, dtype=np.float32)
    ret = np.zeros(t_len, dtype=np.float32)
    gae = 0.0
    for t in range(t_len - 1, -1, -1):
        r = final_reward if t == t_len - 1 else 0.0
        next_v = 0.0 if t == t_len - 1 else values[t + 1]
        delta = r + gamma * next_v - values[t]
        gae = delta + gamma * gae_lambda * gae
        adv[t] = gae
        ret[t] = gae + values[t]
    return adv, ret


@torch.no_grad()
def _collect_rollout_games(
    vec_env,
    learner: TileSeqNet,
    opponent: TileSeqNet | None,
    num_envs: int,
    target_games: int,
    seed_cursor: int,
    learner_seats_per_table: int,
    gamma: float,
    gae_lambda: float,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype | None,
    rng: random.Random,
) -> tuple[dict[str, np.ndarray], dict, int]:
    """Run vectorized Rust games until `target_games` complete; return flat PPO batch."""
    learner.eval()
    if opponent is not None:
        opponent.eval()

    # Assign which seats each table uses for learner vs opponent
    seat_is_learner = np.zeros((num_envs, 4), dtype=np.bool_)
    env_seeds = [0] * num_envs
    for e in range(num_envs):
        env_seeds[e] = seed_cursor
        vec_env.reset_one(e, seed_cursor, seed_cursor % 4)
        seed_cursor += 1
        if opponent is None or learner_seats_per_table >= 4:
            seat_is_learner[e, :] = True
        else:
            chosen = rng.sample(range(4), learner_seats_per_table)
            seat_is_learner[e, chosen] = True

    # Per-(env, seat) trajectory buffers for active games
    traj_tile: list[list[list[np.ndarray]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_glob: list[list[list[np.ndarray]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_seq_t: list[list[list[np.ndarray]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_seq_m: list[list[list[np.ndarray]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_mask: list[list[list[np.ndarray]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_act: list[list[list[int]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_logp: list[list[list[float]]] = [[[] for _ in range(4)] for _ in range(num_envs)]
    traj_val: list[list[list[float]]] = [[[] for _ in range(4)] for _ in range(num_envs)]

    # Completed sample lists
    out_tile: list[np.ndarray] = []
    out_glob: list[np.ndarray] = []
    out_seq_t: list[np.ndarray] = []
    out_seq_m: list[np.ndarray] = []
    out_mask: list[np.ndarray] = []
    out_act: list[int] = []
    out_logp: list[float] = []
    out_adv: list[float] = []
    out_ret: list[float] = []

    completed_games = 0
    learner_scores: list[float] = []
    total_decisions = 0

    while completed_games < target_games:
        env_ids, actors, tile_f, glob_f, seq_t, seq_m, mask_b = vec_env.encode_active_v7()
        n_act = len(env_ids)
        if n_act == 0:
            break
        tile_np, glob_np, seq_t_np, seq_m_np, mask_np = _unpack_v7_batch(
            n_act, tile_f, glob_f, seq_t, seq_m, mask_b
        )

        # Split active steps into learner batch and opponent batch (at most 2 GPU calls)
        is_l = np.array([seat_is_learner[e, a] for e, a in zip(env_ids, actors)], dtype=np.bool_)
        actions_all = np.zeros(n_act, dtype=np.int64)

        l_idx = np.nonzero(is_l)[0]
        if len(l_idx) > 0:
            l_act, l_logp, l_val = _batch_infer(
                learner,
                tile_np[l_idx],
                glob_np[l_idx],
                seq_t_np[l_idx],
                seq_m_np[l_idx],
                mask_np[l_idx],
                device,
                use_amp,
                amp_dtype,
                greedy=False,
            )
            actions_all[l_idx] = l_act
            total_decisions += len(l_idx)
            for k, pos in enumerate(l_idx):
                e = env_ids[pos]
                a = actors[pos]
                # Only train on non-trivial (>1 legal action) decisions to keep gradients sharp
                if int(mask_np[pos].sum()) > 1:
                    traj_tile[e][a].append(tile_np[pos].astype(np.float16))
                    traj_glob[e][a].append(glob_np[pos].astype(np.float16))
                    traj_seq_t[e][a].append(seq_t_np[pos].astype(np.uint8))
                    traj_seq_m[e][a].append(seq_m_np[pos].astype(np.float16))
                    traj_mask[e][a].append(mask_np[pos])
                    traj_act[e][a].append(int(l_act[k]))
                    traj_logp[e][a].append(float(l_logp[k]))
                    traj_val[e][a].append(float(l_val[k]))

        o_idx = np.nonzero(~is_l)[0]
        if len(o_idx) > 0:
            assert opponent is not None
            o_act, _, _ = _batch_infer(
                opponent,
                tile_np[o_idx],
                glob_np[o_idx],
                seq_t_np[o_idx],
                seq_m_np[o_idx],
                mask_np[o_idx],
                device,
                use_amp,
                amp_dtype,
                greedy=False,
            )
            actions_all[o_idx] = o_act

        vec_env.step_active(env_ids, actions_all.tolist())

        # Harvest finished tables and immediately reset them
        fin_flags = vec_env.finished_flags()
        if any(fin_flags):
            scores_all = vec_env.scores_all()
            for e in range(num_envs):
                if not fin_flags[e]:
                    continue
                sc = scores_all[e]
                for s in range(4):
                    if seat_is_learner[e, s]:
                        learner_scores.append(float(sc[s]))
                        if traj_act[e][s]:
                            adv, ret = _compute_gae_for_trajectory(
                                traj_val[e][s], float(sc[s]) / 10.0, gamma, gae_lambda
                            )
                            out_tile.extend(traj_tile[e][s])
                            out_glob.extend(traj_glob[e][s])
                            out_seq_t.extend(traj_seq_t[e][s])
                            out_seq_m.extend(traj_seq_m[e][s])
                            out_mask.extend(traj_mask[e][s])
                            out_act.extend(traj_act[e][s])
                            out_logp.extend(traj_logp[e][s])
                            out_adv.extend(adv.tolist())
                            out_ret.extend(ret.tolist())
                    traj_tile[e][s].clear()
                    traj_glob[e][s].clear()
                    traj_seq_t[e][s].clear()
                    traj_seq_m[e][s].clear()
                    traj_mask[e][s].clear()
                    traj_act[e][s].clear()
                    traj_logp[e][s].clear()
                    traj_val[e][s].clear()

                completed_games += 1
                if completed_games < target_games:
                    env_seeds[e] = seed_cursor
                    vec_env.reset_one(e, seed_cursor, seed_cursor % 4)
                    seed_cursor += 1
                    if opponent is not None and learner_seats_per_table < 4:
                        seat_is_learner[e, :] = False
                        seat_is_learner[e, rng.sample(range(4), learner_seats_per_table)] = True

    batch = {
        "tile_obs": np.stack(out_tile, axis=0),
        "global_obs": np.stack(out_glob, axis=0),
        "seq_tiles": np.stack(out_seq_t, axis=0),
        "seq_meta": np.stack(out_seq_m, axis=0),
        "legal_mask": np.stack(out_mask, axis=0),
        "actions": np.asarray(out_act, dtype=np.int64),
        "old_logp": np.asarray(out_logp, dtype=np.float32),
        "advantages": np.asarray(out_adv, dtype=np.float32),
        "returns": np.asarray(out_ret, dtype=np.float32),
    }
    stats = {
        "games": completed_games,
        "samples": len(out_act),
        "decisions": total_decisions,
        "mean_score": float(np.mean(learner_scores)) if learner_scores else 0.0,
    }
    return batch, stats, seed_cursor


@torch.no_grad()
def _evaluate_paired_vs_anchor(
    learner: TileSeqNet,
    anchor: TileSeqNet,
    num_deals: int,
    eval_envs: int,
    seed_start: int,
    cfg,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype | None,
) -> dict:
    """Fast 4-seat-rotated paired eval (1 learner vs 3 SL-anchor seats) in `RustVecEnv`."""
    import mahjong_rust

    learner.eval()
    anchor.eval()

    # Build schedule: each deal runs 4 rotations so learner plays every seat of every deal
    schedule: list[tuple[int, int, int]] = []  # (deal_idx, seed, learner_seat)
    for d in range(num_deals):
        seed = seed_start + d
        for rot in range(4):
            schedule.append((d, seed, rot))

    n_envs = min(eval_envs, len(schedule))
    vec = mahjong_rust.RustVecEnv(
        n_envs,
        base_score=cfg.base_score,
        max_fan=cfg.max_fan,
        self_draw_mode=cfg.self_draw_mode,
    )
    cursor = 0
    active_meta: list[tuple[int, int, int] | None] = [None] * n_envs
    for e in range(n_envs):
        d, seed, l_seat = schedule[cursor]
        cursor += 1
        vec.reset_one(e, seed, seed % 4)
        active_meta[e] = (d, seed, l_seat)

    deal_scores: list[list[float]] = [[] for _ in range(num_deals)]
    finished_count = 0
    t0 = time.time()

    while finished_count < len(schedule):
        env_ids, actors, tile_f, glob_f, seq_t, seq_m, mask_b = vec.encode_active_v7()
        n_act = len(env_ids)
        if n_act == 0:
            break
        tile_np, glob_np, seq_t_np, seq_m_np, mask_np = _unpack_v7_batch(
            n_act, tile_f, glob_f, seq_t, seq_m, mask_b
        )
        is_l = np.array(
            [active_meta[e] is not None and active_meta[e][2] == a for e, a in zip(env_ids, actors)],
            dtype=np.bool_,
        )
        actions_all = np.zeros(n_act, dtype=np.int64)
        l_idx = np.nonzero(is_l)[0]
        if len(l_idx) > 0:
            l_act, _, _ = _batch_infer(
                learner,
                tile_np[l_idx],
                glob_np[l_idx],
                seq_t_np[l_idx],
                seq_m_np[l_idx],
                mask_np[l_idx],
                device,
                use_amp,
                amp_dtype,
                greedy=True,
            )
            actions_all[l_idx] = l_act
        o_idx = np.nonzero(~is_l)[0]
        if len(o_idx) > 0:
            o_act, _, _ = _batch_infer(
                anchor,
                tile_np[o_idx],
                glob_np[o_idx],
                seq_t_np[o_idx],
                seq_m_np[o_idx],
                mask_np[o_idx],
                device,
                use_amp,
                amp_dtype,
                greedy=True,
            )
            actions_all[o_idx] = o_act

        vec.step_active(env_ids, actions_all.tolist())

        fin_flags = vec.finished_flags()
        if any(fin_flags):
            scores_all = vec.scores_all()
            for e in range(n_envs):
                if not fin_flags[e] or active_meta[e] is None:
                    continue
                d, _, l_seat = active_meta[e]
                deal_scores[d].append(float(scores_all[e][l_seat]))
                finished_count += 1
                if cursor < len(schedule):
                    nd, nseed, nl_seat = schedule[cursor]
                    cursor += 1
                    vec.reset_one(e, nseed, nseed % 4)
                    active_meta[e] = (nd, nseed, nl_seat)
                else:
                    active_meta[e] = None

    # Paired deal-level means (cancels deal luck across the 4 rotations)
    deal_means = [float(np.mean(sc)) for sc in deal_scores if sc]
    mean_score = float(np.mean(deal_means)) if deal_means else 0.0
    sd = float(np.std(deal_means, ddof=1)) if len(deal_means) > 1 else 0.0
    ci95 = 1.96 * sd / math.sqrt(max(1, len(deal_means)))
    return {
        "deals": num_deals,
        "games": finished_count,
        "score_vs_sl": round(mean_score, 4),
        "ci95": round(ci95, 4),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def _save_policy_ckpt(path: Path, model: TileSeqNet, update: int, eval_metrics: dict | None) -> None:
    tmp = path.with_suffix(".tmp.pt")
    torch.save(
        {
            "architecture": "tile_seq_v7",
            "encoder_version": "rust.encoder.v7",
            "model_config": model.config.to_dict(),
            "model_state_dict": model.state_dict(),
            "update": update,
            "eval_metrics": eval_metrics,
        },
        tmp,
    )
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Vectorized GPU Self-Play PPO for TileSeqNet (encoder.v7).")
    parser.add_argument("--init", type=Path, required=True, help="Initial SL warm-start checkpoint (best_v7_sl.pt)")
    parser.add_argument("--out", type=Path, default=Path("outputs/v7_ppo_run1"))
    parser.add_argument("--num-envs", type=int, default=256, help="Parallel Rust tables")
    parser.add_argument("--games-per-update", type=int, default=512, help="Completed games per PPO update")
    parser.add_argument("--updates", type=int, default=2000, help="Total PPO updates")
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--minibatch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.001, help="Low entropy (Mortal-style)")
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ref-kl-coef", type=float, default=0.01, help="Relaxed KL penalty to SL anchor")
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--critic-warmup", type=int, default=10, help="Initial updates training value_head only")
    parser.add_argument("--learner-seats", type=int, default=2, help="Learner seats per table (1..4; 4 = pure self-play)")
    parser.add_argument("--anchor-prob", type=float, default=0.2, help="Prob of playing vs frozen SL anchor")
    parser.add_argument("--snapshot-every", type=int, default=25, help="Save & add snapshot to pool every N updates")
    parser.add_argument("--pool-size", type=int, default=16, help="Max historical snapshots kept in pool")
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-deals", type=int, default=250, help="Paired deals (x4 rotations = 1000 games)")
    parser.add_argument("--eval-seed-start", type=int, default=900_000)
    parser.add_argument("--seed", type=int, default=100_000)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    import mahjong_rust

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = _select_device(args.device)
    use_amp, amp_dtype = _amp_settings(device, args.no_amp)
    cfg = active_rule_config()

    args.out.mkdir(parents=True, exist_ok=True)
    snap_dir = args.out / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    (args.out / "reports").mkdir(parents=True, exist_ok=True)

    best_path = args.out / "best_v7_ppo.pt"
    state_path = args.out / "latest_v7_ppo_trainstate.pt"
    hist_path = args.out / "reports" / "v7_ppo_history.json"

    learner, _ = load_tile_seq_model(args.init, device)
    anchor = copy.deepcopy(learner).eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    opponent_model = copy.deepcopy(learner).eval()
    for p in opponent_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(learner.parameters(), lr=args.lr, weight_decay=1e-5)
    scaler = torch.amp.GradScaler(device.type, enabled=(use_amp and amp_dtype == torch.float16))

    start_update = 1
    seed_cursor = args.seed
    total_games_done = 0
    best_eval_score = -1e9
    snapshot_paths: list[str] = []
    history: list[dict] = []

    if args.resume and state_path.is_file():
        st = torch.load(state_path, map_location=device, weights_only=False)
        learner.load_state_dict(st["model_state_dict"])
        optimizer.load_state_dict(st["optimizer_state_dict"])
        if st.get("scaler_state_dict") is not None:
            scaler.load_state_dict(st["scaler_state_dict"])
        start_update = int(st["update"]) + 1
        seed_cursor = int(st["seed_cursor"])
        total_games_done = int(st["total_games_done"])
        best_eval_score = float(st.get("best_eval_score", -1e9))
        snapshot_paths = [p for p in st.get("snapshot_paths", []) if Path(p).is_file()]
        history = list(st.get("history", []))
        print(
            f"Resumed PPO from update {start_update - 1} | games={total_games_done:,} | "
            f"best_eval={best_eval_score:+.4f} | pool={len(snapshot_paths)}",
            flush=True,
        )

    vec_env = mahjong_rust.RustVecEnv(
        args.num_envs,
        base_score=cfg.base_score,
        max_fan=cfg.max_fan,
        self_draw_mode=cfg.self_draw_mode,
    )
    rng = random.Random(args.seed + 777)

    print(
        f"TileSeqNet PPO | device={device} amp={use_amp}({amp_dtype}) | envs={args.num_envs} | "
        f"games/upd={args.games_per_update} | updates={start_update}..{args.updates} | "
        f"ent={args.ent_coef} ref_kl={args.ref_kl_coef} seats={args.learner_seats}",
        flush=True,
    )

    for upd in range(start_update, args.updates + 1):
        t0 = time.time()

        # Pick opponent for this rollout (None if pure 4-seat self-play)
        if args.learner_seats >= 4:
            opp = None
            opp_label = "self4"
        elif not snapshot_paths or rng.random() < args.anchor_prob:
            opp = anchor
            opp_label = "sl_anchor"
        else:
            pick = rng.choice(snapshot_paths)
            ckpt_opp = torch.load(pick, map_location=device, weights_only=False)
            opponent_model.load_state_dict(ckpt_opp["model_state_dict"])
            opp = opponent_model
            opp_label = Path(pick).stem

        batch, r_stats, seed_cursor = _collect_rollout_games(
            vec_env=vec_env,
            learner=learner,
            opponent=opp,
            num_envs=args.num_envs,
            target_games=args.games_per_update,
            seed_cursor=seed_cursor,
            learner_seats_per_table=args.learner_seats,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            rng=rng,
        )
        t_roll = time.time() - t0
        total_games_done += r_stats["games"]

        # Normalize advantages
        adv_np = batch["advantages"]
        adv_np = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)

        n_samples = len(batch["actions"])
        is_warmup = upd <= args.critic_warmup

        # PPO update
        t_opt0 = time.time()
        learner.train()
        if is_warmup:
            for name, p in learner.named_parameters():
                p.requires_grad_("value_head" in name)
        else:
            for p in learner.parameters():
                p.requires_grad_(True)

        idx_gen = np.random.default_rng(args.seed + upd * 997)
        pg_losses, vf_losses, ent_vals, kl_vals, ref_kl_vals = [], [], [], [], []

        for _ in range(args.ppo_epochs):
            perm = idx_gen.permutation(n_samples)
            for start in range(0, n_samples, args.minibatch_size):
                mb = perm[start : start + args.minibatch_size]
                if len(mb) < 8:
                    continue

                tile_t = torch.from_numpy(batch["tile_obs"][mb].astype(np.float32)).to(device, non_blocking=True)
                glob_t = torch.from_numpy(batch["global_obs"][mb].astype(np.float32)).to(device, non_blocking=True)
                seq_tt = torch.from_numpy(batch["seq_tiles"][mb].astype(np.int64)).to(device, non_blocking=True)
                seq_mt = torch.from_numpy(batch["seq_meta"][mb].astype(np.float32)).to(device, non_blocking=True)
                mask_t = torch.from_numpy(batch["legal_mask"][mb]).to(device, non_blocking=True)
                act_t = torch.from_numpy(batch["actions"][mb]).to(device, non_blocking=True)
                old_logp_t = torch.from_numpy(batch["old_logp"][mb]).to(device, non_blocking=True)
                adv_t = torch.from_numpy(adv_np[mb]).to(device, non_blocking=True)
                ret_t = torch.from_numpy(batch["returns"][mb]).to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    out = learner(tile_t, glob_t, seq_tt, seq_mt, legal_mask=mask_t)
                logits = out.policy_logits.float()
                values = out.value.float()

                vf_loss = F.smooth_l1_loss(values, ret_t)

                if is_warmup:
                    loss = vf_loss
                    pg_losses.append(0.0)
                    vf_losses.append(float(vf_loss.item()))
                    ent_vals.append(0.0)
                    kl_vals.append(0.0)
                    ref_kl_vals.append(0.0)
                else:
                    log_probs = F.log_softmax(logits, dim=-1)
                    probs = log_probs.exp()
                    new_logp = log_probs.gather(1, act_t.unsqueeze(-1)).squeeze(-1)
                    ratio = (new_logp - old_logp_t).exp()
                    surr1 = ratio * adv_t
                    surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_t
                    pg_loss = -torch.min(surr1, surr2).mean()

                    # Exact masked entropy
                    ent = -(probs * log_probs.clamp(min=-1e4)).sum(dim=-1).mean()
                    approx_kl = (old_logp_t - new_logp).mean()

                    ref_kl = torch.tensor(0.0, device=device)
                    if args.ref_kl_coef > 0.0:
                        with torch.no_grad():
                            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                                ref_out = anchor(tile_t, glob_t, seq_tt, seq_mt, legal_mask=mask_t)
                            ref_logp = F.log_softmax(ref_out.policy_logits.float(), dim=-1)
                        ref_kl = (probs * (log_probs - ref_logp).clamp(-20.0, 20.0)).sum(dim=-1).mean()

                    loss = pg_loss + args.vf_coef * vf_loss - args.ent_coef * ent + args.ref_kl_coef * ref_kl
                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(vf_loss.item()))
                    ent_vals.append(float(ent.item()))
                    kl_vals.append(float(approx_kl.item()))
                    ref_kl_vals.append(float(ref_kl.item()))

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(learner.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()

        t_opt = time.time() - t_opt0
        gps = r_stats["games"] / max(1e-6, t_roll)

        eval_m = None
        if upd % args.eval_every == 0 or upd == args.updates:
            eval_m = _evaluate_paired_vs_anchor(
                learner=learner,
                anchor=anchor,
                num_deals=args.eval_deals,
                eval_envs=args.num_envs,
                seed_start=args.eval_seed_start,
                cfg=cfg,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            if eval_m["score_vs_sl"] > best_eval_score:
                best_eval_score = eval_m["score_vs_sl"]
                _save_policy_ckpt(best_path, learner, upd, eval_m)

        if upd % args.snapshot_every == 0:
            sp = snap_dir / f"v7_ppo_upd_{upd:04d}.pt"
            _save_policy_ckpt(sp, learner, upd, eval_m)
            snapshot_paths.append(str(sp))
            if len(snapshot_paths) > args.pool_size:
                snapshot_paths = snapshot_paths[-args.pool_size :]

        rec = {
            "update": upd,
            "total_games": total_games_done,
            "warmup": is_warmup,
            "opp": opp_label,
            "rollout_games": r_stats["games"],
            "rollout_samples": n_samples,
            "rollout_score": round(r_stats["mean_score"], 4),
            "rollout_sec": round(t_roll, 2),
            "opt_sec": round(t_opt, 2),
            "games_per_sec": round(gps, 1),
            "pg_loss": round(float(np.mean(pg_losses)), 5),
            "vf_loss": round(float(np.mean(vf_losses)), 5),
            "entropy": round(float(np.mean(ent_vals)), 5),
            "kl": round(float(np.mean(kl_vals)), 5),
            "ref_kl": round(float(np.mean(ref_kl_vals)), 5),
            "eval": eval_m,
        }
        history.append(rec)

        tmp_st = state_path.with_suffix(".tmp.pt")
        torch.save(
            {
                "update": upd,
                "seed_cursor": seed_cursor,
                "total_games_done": total_games_done,
                "best_eval_score": best_eval_score,
                "snapshot_paths": snapshot_paths,
                "model_config": learner.config.to_dict(),
                "model_state_dict": learner.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
                "history": history,
            },
            tmp_st,
        )
        os.replace(tmp_st, state_path)
        hist_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

        eval_str = ""
        if eval_m is not None:
            eval_str = f" | EVAL vs SL: {eval_m['score_vs_sl']:+.4f}±{eval_m['ci95']:.4f} ({eval_m['games']}g, {eval_m['elapsed_sec']}s)"
        tag = "[WARMUP] " if is_warmup else ""
        print(
            f"{tag}[Upd {upd:04d}/{args.updates:04d}] games={total_games_done:,} ({gps:.1f} g/s) | "
            f"opp={opp_label} sc={rec['rollout_score']:+.3f} n={n_samples:,} | "
            f"vf={rec['vf_loss']:.4f} ent={rec['entropy']:.3f} kl={rec['kl']:.4f} rKL={rec['ref_kl']:.4f} | "
            f"roll={t_roll:.1f}s opt={t_opt:.1f}s{eval_str}",
            flush=True,
        )

    print(f"\nPPO finished ({total_games_done:,} games). Best eval vs SL={best_eval_score:+.4f} -> {best_path}", flush=True)


if __name__ == "__main__":
    main()
