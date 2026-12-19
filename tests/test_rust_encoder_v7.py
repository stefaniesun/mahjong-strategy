"""Smoke test & throughput benchmark for Rust `encoder.v7` + `RustVecEnv` + `TileSeqNet`.

Usage (after rebuilding `cd rust_engine && maturin develop --release`):
    python tests/test_rust_encoder_v7.py --envs 128 --bench-games 2000
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from learning.models.tile_seq_net import TileSeqNet, TileSeqNetConfig


def test_single_encode_and_leak_free(mahjong_rust) -> None:
    dims = mahjong_rust.v7_dims()
    assert dims == (27, 42, 48, 72, 7, 637), f"unexpected v7_dims: {dims}"

    g = mahjong_rust.RustGame(1, 3, "add_di")
    g.reset(42, 0)
    actor = g.next_actor()
    assert actor is not None
    t_obs, g_obs, s_tiles, s_meta, mask = g.encode_v7(actor)
    assert len(t_obs) == 27 * 42
    assert len(g_obs) == 48
    assert len(s_tiles) == 72
    assert len(s_meta) == 72 * 7
    assert len(mask) == 637
    assert any(mask), "legal_mask must have at least one legal action"
    assert all(x == 27 for x in s_tiles), "opening swap_three should have 0 discards (all PAD=27)"

    # Play one full game verifying finite values & discard timeline population
    steps = 0
    saw_discard_seq = False
    while not g.finished:
        a = g.next_actor()
        if a is None:
            break
        t_obs, g_obs, s_tiles, s_meta, mask = g.encode_v7(a)
        assert np.all(np.isfinite(t_obs))
        assert np.all(np.isfinite(g_obs))
        assert np.all(np.isfinite(s_meta))
        if g.discard_event_count > 0:
            assert s_tiles[0] < 27
            saw_discard_seq = True
        legal = [i for i, ok in enumerate(mask) if ok]
        assert legal == g.legal_action_indices(a)
        g.step_index(a, legal[0])
        steps += 1
    assert saw_discard_seq, "expected non-empty discard timeline during play"
    print(f"[PASS] single encode_v7 & timeline check ({steps} steps, discards={g.discard_event_count})")


def test_vec_env_and_tile_seq_net(mahjong_rust, num_envs: int, device_str: str) -> None:
    device = torch.device(device_str if device_str != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = TileSeqNet(TileSeqNetConfig()).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"TileSeqNet params: {n_params:,} | device: {device.type}")

    vec = mahjong_rust.RustVecEnv(num_envs, 1, 3, "add_di")
    vec.reset_all(100_000)

    t0 = time.perf_counter()
    rounds = 0
    total_decisions = 0
    with torch.no_grad():
        while True:
            env_ids, actors, t_flat, g_flat, st_flat, sm_flat, m_flat = vec.encode_active_v7()
            bsz = len(env_ids)
            if bsz == 0:
                break
            t_obs = torch.tensor(t_flat, dtype=torch.float32, device=device).view(bsz, 27, 42)
            g_obs = torch.tensor(g_flat, dtype=torch.float32, device=device).view(bsz, 48)
            s_tiles = torch.tensor(st_flat, dtype=torch.long, device=device).view(bsz, 72)
            s_meta = torch.tensor(sm_flat, dtype=torch.float32, device=device).view(bsz, 72, 7)
            mask = torch.tensor(m_flat, dtype=torch.bool, device=device).view(bsz, 637)

            out = model(t_obs, g_obs, s_tiles, s_meta, legal_mask=mask)
            acts = out.policy_logits.argmax(dim=-1).cpu().tolist()
            vec.step_active(env_ids, acts)
            rounds += 1
            total_decisions += bsz

    elapsed = time.perf_counter() - t0
    scores = vec.scores_all()
    assert all(sum(sc) == 0 for sc in scores), "zero-sum violated in RustVecEnv!"
    print(
        f"[PASS] RustVecEnv({num_envs} games) + TileSeqNet batched rollout: "
        f"{total_decisions:,} decisions in {elapsed:.2f}s ({num_envs / elapsed:.1f} games/s, {total_decisions / elapsed:.0f} steps/s)"
    )

    # Quick backward pass sanity check
    model.train()
    vec.reset_all(200_000)
    env_ids, _, t_flat, g_flat, st_flat, sm_flat, m_flat = vec.encode_active_v7()
    b = min(16, len(env_ids))
    t_obs = torch.tensor(t_flat[: b * 27 * 42], dtype=torch.float32, device=device).view(b, 27, 42)
    g_obs = torch.tensor(g_flat[: b * 48], dtype=torch.float32, device=device).view(b, 48)
    s_tiles = torch.tensor(st_flat[: b * 72], dtype=torch.long, device=device).view(b, 72)
    s_meta = torch.tensor(sm_flat[: b * 72 * 7], dtype=torch.float32, device=device).view(b, 72, 7)
    mask = torch.tensor(m_flat[: b * 637], dtype=torch.bool, device=device).view(b, 637)
    out = model(t_obs, g_obs, s_tiles, s_meta, legal_mask=mask)
    loss = out.policy_logits.masked_fill(~mask, 0.0).mean() + out.value.pow(2).mean()
    loss.backward()
    print("[PASS] TileSeqNet backward pass OK")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test & benchmark Rust encoder.v7 + TileSeqNet.")
    parser.add_argument("--envs", type=int, default=64, help="Parallel tables in RustVecEnv neural benchmark")
    parser.add_argument("--bench-games", type=int, default=2000, help="Games for pure-Rust v7 encode benchmark")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    import mahjong_rust

    test_single_encode_and_leak_free(mahjong_rust)
    n, steps, sec, gps = mahjong_rust.benchmark_v7_encode(args.bench_games, 1, 1, 3, "add_di")
    print(f"[BENCH] Pure Rust engine + encoder.v7: {n} games | {steps:,} steps | {sec:.3f}s | {gps:,.1f} games/s")
    test_vec_env_and_tile_seq_net(mahjong_rust, args.envs, args.device)


if __name__ == "__main__":
    main()
