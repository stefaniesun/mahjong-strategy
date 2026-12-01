"""冻结换牌策略诊断：仅输出模型内指标，不代表实战胜率。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from engine.game import Game
from engine.tiles import Tile, tile_to_str
from assistant import swap_v2 as old
from assistant.zoo.v11_astra.pkg import swap_v2 as new
from assistant.zoo.v11_astra.pkg.void_v3 import score_void_candidates_v3

METRICS = ("shanten", "void_cnt", "live")


def tiles(indices):
    return [tile_to_str(Tile.from_index(i)) for i in indices]


def expectation(counts, action, support, is_dealer, direction):
    remaining = list(counts)
    assert len(action) == 3 and len({i // 9 for i in action}) == 1
    for i in action:
        remaining[i] -= 1
    assert min(remaining) >= 0
    result = dict.fromkeys(METRICS, 0.0)
    for suit, a, b, c, weight in support:
        trial = remaining.copy()
        for rank in (a, b, c):
            trial[9 * suit + rank] += 1
        assert max(trial) <= 4 and sum(trial) == sum(counts)
        best = score_void_candidates_v3(
            trial, is_dealer=is_dealer, swap_out_suit=action[0] // 9,
            swap_in_suit=suit, swap_direction=direction,
        )[0]
        for key in METRICS:
            result[key] += weight * best[key]
    return result


def summarize(rows):
    result = {"hands": len(rows)}
    for model in ("old", "new"):
        result[model] = {
            key: sum(row["expectation"][model][key] for row in rows) / len(rows)
            for key in METRICS
        } if rows else {}
    result["new_minus_old"] = {
        key: result["new"][key] - result["old"][key] for key in METRICS
    } if rows else {}
    return result


def main():
    started = perf_counter()
    paths = [Path(module.__file__) for module in (old, new)]
    initial_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    rows = []
    timing = {"old_selection_seconds": 0.0, "new_selection_seconds": 0.0, "evaluation_seconds": 0.0}
    for seed in range(120000, 120100):
        state = Game(seed=seed, dealer=0).reset()
        for seat, hand in enumerate(state.hands):
            counts = tuple(hand.counts)
            kwargs = dict(is_dealer=seat == state.dealer,
                          receiver_is_dealer=(seat - state.swap_direction) % 4 == state.dealer,
                          swap_direction=state.swap_direction, exact_live=False)
            actions = {}
            # 交替顺序，减弱系统负载及缓存预热的顺序影响。
            order = (("old", old), ("new", new)) if (seed + seat) % 2 == 0 else (("new", new), ("old", old))
            for name, module in order:
                before = perf_counter()
                actions[name] = module.choose_swap_v2_indices(counts, **kwargs)
                timing[name + "_selection_seconds"] += perf_counter() - before
            before = perf_counter()
            # 使用完整候选支持集（12个散张模板及10个对子模板），双方完全共用。
            support = new._incoming_distribution(new.split_suits(counts), exact=True)
            assert abs(sum(row[4] for row in support) - 1.0) < 1e-10
            expected = {name: expectation(counts, action, support, kwargs["is_dealer"], state.swap_direction)
                        for name, action in actions.items()}
            timing["evaluation_seconds"] += perf_counter() - before
            rows.append(dict(seed=seed, seat=seat, dealer=state.dealer, swap_direction=state.swap_direction,
                             hand=tiles(i for i, n in enumerate(counts) for _ in range(n)),
                             counts27=counts, old=tiles(actions["old"]), new=tiles(actions["new"]),
                             old_indices=actions["old"], new_indices=actions["new"],
                             changed=actions["old"] != actions["new"], support_size=len(support),
                             expectation=expected,
                             new_minus_old={key: expected["new"][key] - expected["old"][key] for key in METRICS}))
        if (seed + 1) % 10 == 0:
            print(f"已完成 {seed - 119999}/100 副", flush=True)
    changed = [row for row in rows if row["changed"]]
    final_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    assert initial_hashes == final_hashes, "诊断期间策略源码发生变化，结果不应混用"
    timing["total_seconds"] = perf_counter() - started
    report = dict(
        methodology={"note": "模型内评价，非实战胜率；不评估送牌收益、后续博弈或结算。",
                     "old": old.__name__, "new": new.__name__, "seed_range_inclusive": [120000, 120099],
                     "dealer": 0, "seat_index_base": 0, "selection_exact_live": False,
                     "incoming_model": "冻结候选 _incoming_distribution(exact=True)，按初始手牌构造，同手双方共用支持集与权重；对子混合质量0.10为假设",
                     "void_model": "冻结候选真实 score_void_candidates_v3，传入换出/换入花色和实际方向",
                     "live": "v3返回的精确有效进张张数，不是胜率或实战未知牌池估计",
                     "delta": "new_minus_old：shanten/void_cnt负值较好，live正值较好；指标有权衡，不能单独推断策略优劣",
                     "timing": "单进程一次运行，交替调用顺序，包含缓存效应与并行外部任务负载，非独立性能基准"},
        source_sha256=initial_hashes, action_differences=len(changed), action_difference_rate=len(changed) / len(rows),
        all_hands=summarize(rows), changed_hands=summarize(changed),
        by_seat={str(seat): summarize([r for r in rows if r["seat"] == seat]) for seat in range(4)},
        timing=timing, examples=changed[:12], hands=rows,
    )
    output = Path(__file__).with_name("swap_diagnostics.json")
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("action_differences", "action_difference_rate", "all_hands", "changed_hands", "timing")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
