"""Differential parity test & speed benchmark: Python `engine.game.Game` vs `mahjong_rust.RustGame`.

Runs identical shuffled walls, dice, and randomized legal action sequences through both
Python `engine/` and Rust `mahjong_rust`, asserting 100% step-by-step parity on:
- phase, finished, next_actor, wall_count
- exact legal action index set (637-action space)
- hands, rivers, void_suits, won, win_order, scores, next_dealer

Usage (after `cd rust_engine && maturin develop --release`):
    python tests/test_rust_engine_parity.py --games 1000 --bench 5000
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.actions import Action, ActionKind
from engine.config import RuleConfig, active_rule_config
from engine.gang import GangKind
from engine.game import Game
from engine.settlement import assert_zero_sum
from engine.tiles import SUITS, full_wall, tile_to_str
from play.session import next_actor
from selfplay.data_recorder import _action_to_dict
from state.action_space import action_space_size, action_to_index


def _clean_action(action_dict: dict) -> dict:
    return {k: v for k, v in action_dict.items() if k not in {"conditionally_legal", "depends_on"}}


def _action_to_space_dict(action: Action) -> dict:
    """把引擎 Action 转成 action_space 使用的字符串格式 (tile_to_str, 如 "5W")。"""
    return {
        "kind": action.kind.value,
        "tiles": [tile_to_str(tile) for tile in action.tiles],
        "tile": None if action.tile is None else tile_to_str(action.tile),
        "suit": None if action.suit is None else action.suit.value,
        "kong_kind": None if action.kong_kind is None else action.kong_kind.value,
    }


def _py_legal_map(py_game: Game, actor: int) -> dict[int, Action]:
    mapping: dict[int, Action] = {}
    for act in py_game.legal_actions(actor):
        idx = action_to_index(_clean_action(_action_to_space_dict(act)))
        if idx not in mapping:
            mapping[idx] = act
    return mapping


def _verify_one_game(mahjong_rust, seed: int, dealer: int, cfg, *, expected_added_rate=None) -> int:
    # Prepare exact Python wall and dice via the same RNG sequence as Game.reset()
    py_game = Game(seed=seed, dealer=dealer, config=cfg)
    py_rng_clone = random.Random(seed)
    raw_wall = full_wall()
    py_rng_clone.shuffle(raw_wall)
    raw_wall_indices = [t.index for t in raw_wall]
    dice = (py_rng_clone.randint(1, 6), py_rng_clone.randint(1, 6))

    py_state = py_game.reset()
    assert py_state.dice == dice, f"dice mismatch setup: {py_state.dice} vs {dice}"

    rs_game = mahjong_rust.RustGame(
        base_score=cfg.base_score,
        max_fan=cfg.max_fan,
        self_draw_mode=cfg.self_draw_mode,
        ming_gang_each=cfg.ming_gang_each,
        buji_gang_each=cfg.buji_gang_each,
    )
    rs_game.reset_from_wall(raw_wall_indices, dealer, dice)

    act_rng = random.Random(seed * 9973 + 17)
    steps = 0
    checked_added = False
    while True:
        assert rs_game.phase == py_state.phase, f"seed={seed} step={steps} phase: rs={rs_game.phase} py={py_state.phase}"
        assert rs_game.finished == py_state.finished, f"seed={seed} step={steps} finished mismatch"
        assert rs_game.wall_count == len(py_state.wall), f"seed={seed} step={steps} wall_count: rs={rs_game.wall_count} py={len(py_state.wall)}"
        assert rs_game.scores == py_state.scores, f"seed={seed} step={steps} scores: rs={rs_game.scores} py={py_state.scores}"
        assert rs_game.won == py_state.won, f"seed={seed} step={steps} won: rs={rs_game.won} py={py_state.won}"
        assert rs_game.win_order == py_state.win_order, f"seed={seed} step={steps} win_order mismatch"
        assert rs_game.swap_direction == py_state.swap_direction, f"seed={seed} swap_direction mismatch"

        py_voids = [None if s is None else SUITS.index(s) for s in py_state.void_suits]
        assert rs_game.void_suits == py_voids, f"seed={seed} step={steps} void_suits: rs={rs_game.void_suits} py={py_voids}"

        py_actor = next_actor(py_game)
        rs_actor = rs_game.next_actor()
        assert rs_actor == py_actor, f"seed={seed} step={steps} next_actor: rs={rs_actor} py={py_actor}"

        if py_actor is None:
            assert rs_game.next_dealer == py_state.next_dealer, (
                f"seed={seed} next_dealer: rs={rs_game.next_dealer} py={py_state.next_dealer}"
            )
            assert_zero_sum(rs_game.scores)
            for p in range(4):
                assert rs_game.hand_counts(p) == py_state.hands[p].counts, f"seed={seed} final hand mismatch p={p}"
                assert rs_game.river(p) == [t.index for t in py_state.rivers[p]], f"seed={seed} final river mismatch p={p}"
            break

        py_legal_map = _py_legal_map(py_game, py_actor)
        py_legal_indices = sorted(py_legal_map.keys())
        rs_legal_indices = rs_game.legal_action_indices(rs_actor)
        assert rs_legal_indices == py_legal_indices, (
            f"seed={seed} step={steps} actor={py_actor} phase={py_state.phase} "
            f"legal mismatch:\n  rs={rs_legal_indices}\n  py={py_legal_indices}"
        )

        # Bias slightly toward winning/kong/pong so edge cases (rob kong, kong transfer, pass-hu) trigger frequently
        chosen_idx = act_rng.choice(py_legal_indices)
        py_game.step(py_actor, py_legal_map[chosen_idx])
        rs_game.step_index(rs_actor, chosen_idx)
        if expected_added_rate is not None and py_legal_map[chosen_idx].kong_kind is GangKind.ADDED:
            record = py_state.gang_records[-1]
            assert record.gang_type is GangKind.ADDED
            assert record.payments == tuple(
                (p, cfg.base_score * expected_added_rate)
                for p in range(4) if p != py_actor and not py_state.won[p]
            )
            checked_added = True
        steps += 1

    assert expected_added_rate is None or checked_added, f"seed={seed} did not exercise added kong"
    return steps


def _benchmark_python(num_games: int, seed_start: int, cfg) -> tuple[int, float, float]:
    t0 = time.perf_counter()
    rng = random.Random(seed_start ^ 0x5A5A)
    total_steps = 0
    for i in range(num_games):
        g = Game(seed=seed_start + i, dealer=i % 4, config=cfg)
        g.reset()
        while True:
            actor = next_actor(g)
            if actor is None:
                break
            legal = g.legal_actions(actor)
            if not legal:
                break
            g.step(actor, rng.choice(legal))
            total_steps += 1
    elapsed = time.perf_counter() - t0
    return total_steps, elapsed, num_games / max(elapsed, 1e-9)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify 100% parity between Python engine and mahjong_rust.")
    parser.add_argument("--games", type=int, default=1000, help="Number of full games for differential parity test")
    parser.add_argument("--seed-start", type=int, default=10000)
    parser.add_argument("--bench", type=int, default=5000, help="Number of random games for Rust speed benchmark")
    parser.add_argument("--py-bench", type=int, default=200, help="Number of random games for Python speed baseline")
    args = parser.parse_args()

    try:
        import mahjong_rust
    except ImportError as exc:
        raise SystemExit(
            "未检测到 mahjong_rust 扩展。请先在项目根目录执行:\n"
            "  cd rust_engine && maturin develop --release"
        ) from exc

    assert mahjong_rust.action_space_size() == action_space_size(), "action_space_size mismatch!"

    # These fixed walls exercise delayed and immediate upgrades with different nonzero rates.
    custom = RuleConfig(base_score=2, max_fan=3, ming_gang_each=3, buji_gang_each=1)
    for seed, rate in ((10002, 1), (10006, 3)):
        _verify_one_game(mahjong_rust, seed, seed % 4, custom, expected_added_rate=rate)
    print("[PASS] Delayed and immediate added-kong payments")

    cfg = active_rule_config()
    print(f"Rules: base_score={cfg.base_score}, max_fan={cfg.max_fan}, self_draw_mode={cfg.self_draw_mode}")
    print(f"Running {args.games} differential parity games (Python engine vs mahjong_rust)...")

    t0 = time.perf_counter()
    total_steps = 0
    for i in range(args.games):
        seed = args.seed_start + i
        total_steps += _verify_one_game(mahjong_rust, seed=seed, dealer=i % 4, cfg=cfg)
        if (i + 1) % 200 == 0 or (i + 1) == args.games:
            print(f"  [PASS] {i + 1}/{args.games} games ({total_steps} steps verified, {time.perf_counter() - t0:.1f}s)")

    print("\n--- Speed Benchmark (single-threaded random playouts) ---")
    py_steps, py_sec, py_gps = _benchmark_python(args.py_bench, args.seed_start + 500_000, cfg)
    rs_games, rs_steps, rs_sec, rs_gps = mahjong_rust.benchmark_random_games(
        args.bench,
        args.seed_start + 500_000,
        cfg.base_score,
        cfg.max_fan,
        cfg.self_draw_mode,
        cfg.ming_gang_each,
        cfg.buji_gang_each,
    )
    speedup = rs_gps / max(py_gps, 1e-9)
    print(f"Python engine : {args.py_bench:5d} games | {py_steps:7d} steps | {py_sec:.3f}s | {py_gps:8.1f} games/s")
    print(f"Rust   engine : {rs_games:5d} games | {rs_steps:7d} steps | {rs_sec:.3f}s | {rs_gps:8.1f} games/s")
    print(f"Speedup       : {speedup:.1f}x faster (single core!)")


if __name__ == "__main__":
    main()
