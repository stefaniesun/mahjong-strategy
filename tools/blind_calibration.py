"""盲测包的统计标定：假阳性率 + 检出率（power）。

两个问题必须先用数字回答，否则「盲测」只是感觉：

1. **假阳性率**：给一份真值差=0 的包，分析器有多大概率报出「显著」？
   8 个指标各按 1.96 判定，族错误率会明显高于 5%。
2. **检出率**：真效果 0.218 时，400 副的包有多大概率看出来？
   如果只有三成，那「小包上看出来的显著」本身就是运气。

用法:
  python tools/blind_calibration.py --null outputs/blind/C_null.json \
      --effect outputs/blind/A_large.json --size 400 --reps 500
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st

METRIC_KEYS = ["won_rate", "self_draw_rate", "flush_rate", "big_win_rate",
               "blowup_rate", "unready_rate", "deal_in", "kongs"]


def _stats(deals: list[dict]):
    """返回 {key: (mean_diff, se)} 与净分的 (mean, se)。"""
    n = len(deals)
    out = {}
    for k in ["score"] + METRIC_KEYS:
        d = [x["P1"][k] - x["P0"][k] for x in deals]
        m = st.mean(d)
        sd = st.stdev(d) if n > 1 else 0.0
        out[k] = (m, sd / math.sqrt(n) if n else 0.0)
    return out


def _trial(deals: list[dict]) -> dict:
    s = _stats(deals)
    n_sig_metric = sum(1 for k in METRIC_KEYS if abs(s[k][0] / s[k][1]) >= 1.96 if s[k][1])
    score_z = s["score"][0] / s["score"][1] if s["score"][1] else 0.0
    return {
        "score_sig": abs(score_z) >= 1.96,
        "score_z": score_z,
        "n_sig_metric": n_sig_metric,
        "any_metric_sig": n_sig_metric >= 1,
        "three_metric_sig": n_sig_metric >= 3,
        "bonf_metric_sig": sum(1 for k in METRIC_KEYS
                               if s[k][1] and abs(s[k][0] / s[k][1]) >= 2.73),
    }


def run(path: str, size: int, reps: int, seed: int = 11) -> list[dict]:
    """无放回抽子集，估「真效果下报显著」的概率（检出率）。"""
    pack = json.load(open(path, encoding="utf-8"))
    deals = pack["deals"]
    rng = random.Random(seed)
    if size > len(deals):
        size = len(deals)
    return [_trial(rng.sample(deals, size)) for _ in range(reps)]


def run_permute(path: str, size: int, reps: int, seed: int = 13) -> list[dict]:
    """置换检验估假阳性率：每副独立随机交换 P0/P1 标签。

    这样真值差被抹平（期望 0），但方差结构、配对相关性完全保留，
    且不受原包副数限制。
    """
    pack = json.load(open(path, encoding="utf-8"))
    deals = pack["deals"]
    rng = random.Random(seed)
    if size < len(deals):
        deals = rng.sample(deals, size)
    out = []
    for _ in range(reps):
        flipped = []
        for d in deals:
            if rng.random() < 0.5:
                flipped.append({"P0": d["P1"], "P1": d["P0"]})
            else:
                flipped.append({"P0": d["P0"], "P1": d["P1"]})
        out.append(_trial(flipped))
    return out


def report(label: str, trials: list[dict]) -> None:
    n = len(trials)
    def pct(k):
        return sum(1 for t in trials if (t[k] if isinstance(t[k], bool) else t[k] > 0)) / n
    print(f"--- {label}  (reps={n}) ---")
    print(f"  净分报显著          : {pct('score_sig'):6.1%}")
    print(f"  至少 1 个机制指标显著: {pct('any_metric_sig'):6.1%}   <- 未校正族错误率")
    print(f"  ≥3 个机制指标显著    : {pct('three_metric_sig'):6.1%}")
    bonf = sum(1 for t in trials if t["bonf_metric_sig"] >= 1) / n
    print(f"  Bonferroni(z>=2.73) : {bonf:6.1%}")
    print(f"  净分 z 均值          : {st.mean(t['score_z'] for t in trials):+.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--null", help="真值差=0 的包（可选，仅用于展示）")
    ap.add_argument("--effect", help="真效果包：同时用于检出率与置换法假阳性率")
    ap.add_argument("--size", type=int, default=400)
    ap.add_argument("--reps", type=int, default=500)
    args = ap.parse_args()

    print(f"=== 抽样规模 {args.size} 副 ===\n")
    if args.effect:
        t = run(args.effect, args.size, args.reps)
        report(f"检出率  真值≈0.22  ({args.effect})", t)
        print()
        t = run_permute(args.effect, args.size, args.reps)
        report(f"假阳性率  置换法(标签随机翻转)  ({args.effect})", t)
    elif args.null:
        t = run(args.null, args.size, args.reps)
        report(f"假阳性率  真值=0  ({args.null})", t)
