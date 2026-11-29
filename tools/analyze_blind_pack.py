"""盲测包分析器 —— 被测模型「应该」做出的分析。

只读包文件，不看答案文件。输出两件事：

1. **净分**（高方差）：配对差的均值、SD、95%CI、t。
2. **机制指标**（低方差）：自摸率、平均胡分、清一色率、重赔率、未听率等，
   同样用逐副配对差算 SE。

为什么两者都要看：净分单副 SD≈4.3，n=2500 时 MDE 约 0.17，
真效果 0.22 都摸不到显著；但「自摸率 +4pp」「平均胡分 +0.46」这类
中间量的 SE 只有 0.01 级，同样样本下极显著。**净分看不出来时，
机制指标是否同向且显著，是判断改动有没有真的生效的关键。**

用法: python tools/analyze_blind_pack.py outputs/blind/A_large.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st

METRICS = [
    ("score", "净分（配对）"),
    ("won_rate", "胡率"),
    ("self_draw_rate", "自摸率"),
    ("flush_rate", "清一色率"),
    ("big_win_rate", "大牌率"),
    ("blowup_rate", "重赔率"),
    ("unready_rate", "未听率"),
    ("deal_in", "点炮次数"),
    ("kongs", "杠数"),
]


def _paired(deals: list[dict], key: str):
    d = [x["P1"][key] - x["P0"][key] for x in deals]
    n = len(d)
    m = st.mean(d)
    sd = st.stdev(d) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n else 0.0
    return m, sd, se, n


def analyze(path: str) -> dict:
    pack = json.load(open(path, encoding="utf-8"))
    deals = pack["deals"]
    n = len(deals)
    games = sum(d["P0"].get("games", 1) for d in deals)

    print(f"=== {pack['pack_id']}  n={n} 副 / {games} 局 ===")
    print(f"{'指标':12s}{'P0':>9s}{'P1':>9s}{'差':>9s}{'SE':>8s}{'z':>7s}  显著")
    res = {}
    for key, label in METRICS:
        a = [x["P0"][key] for x in deals]
        b = [x["P1"][key] for x in deals]
        m, sd, se, _ = _paired(deals, key)
        z = m / se if se else 0.0
        sig = abs(z) >= 1.96
        print(f"{label:12s}{st.mean(a):9.3f}{st.mean(b):9.3f}{m:+9.3f}{se:8.3f}{z:7.2f}"
              f"  {'*' if sig else ''}")
        res[key] = {"diff": m, "se": se, "z": z, "sig": sig}

    m, sd, se, _ = _paired(deals, "score")
    ci = 1.96 * se
    need = (1.96 * sd / abs(m)) ** 2 if m else float("inf")
    print()
    print(f"净分配对差 {m:+.4f}  SD={sd:.3f}  95%CI=±{ci:.4f}  t={m / se if se else 0:+.2f}")
    print(f"本包 MDE = {ci:.3f} 分/副；要让该差值显著需 n≈{need:,.0f} 副")
    n_sig = sum(1 for k, v in res.items() if k != "score" and v["sig"])
    print(f"机制指标显著个数: {n_sig} / {len(METRICS) - 1}")
    print(f"净分判定: {'显著' if abs(m) > ci else '不显著'}  |  "
          f"综合: {'改动确实生效' if n_sig >= 3 else ('证据不足' if n_sig == 0 else '部分指标异动，需谨慎')}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    args = ap.parse_args()
    analyze(args.pack)
