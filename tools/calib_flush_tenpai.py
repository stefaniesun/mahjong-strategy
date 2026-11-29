"""标定 A 方案要用的核心概率: P(做成清一色听牌 | 暗牌主花色张数, 向听, 剩余摸牌次数)。

为什么需要它
----------
现有 EV 里"要不要退一步做清一色"是拍脑袋的线性红利(`_flush_potential_bonus`),
而"退向听"的代价是线性的(-2.6/向听)、大牌收益是 log 压缩的(ln(1+2^番)),
量纲不一致 -> 公式结构上不允许为大牌退听。

方案 A 要把这一处判别换成线性期望得分:
    E = P(做成听牌 | 现状, 剩余巡) x P(听牌后胡出) x 得分
P(听牌后胡出) 用常数(可配), P(做成听牌) 就是本工具标出来的量。

模型假设(全部保守侧)
------------------
1. 只算自己摸, 不算对手喂牌/放炮/碰牌 —— 真实情况下对手缺该门会持续打该色, 实际概率更高;
2. 缺门的牌进来必然是废张(占掉一次摸牌), 已计入 -> 有效巡数 < 名义巡数;
3. 手牌按"清一色就必须清干净异色牌"逐张替换, 不保留混色妥协。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from assistant.own_hand import fast_shanten_hand

MAX_DRAWS = 24
SUIT_CN = ("万", "条", "筒")


# ---------------------------------------------------------------- 基础工具
def new_hand() -> list[int]:
    return [0] * 27


def dom_range(dom: int) -> range:
    return range(dom * 9, dom * 9 + 9)


def make_pool(hand: list[int]) -> list[int]:
    """牌墙 = 108 张 - 手上 13(或10/7) 张。缺门的牌也在池里(摸到就是废张)。"""
    pool = [4] * 27
    for i, c in enumerate(hand):
        pool[i] -= c
    return pool


def draw(pool: list[int], rng: random.Random) -> int:
    total = sum(pool)
    if total <= 0:
        return -1
    r = rng.randrange(total)
    for i, c in enumerate(pool):
        if r < c:
            pool[i] -= 1
            return i
        r -= c
    return -1


def sample_tiles(n: int, suits: list[int], rng: random.Random) -> list[int] | None:
    """从指定花色里均匀抽 n 张(每种最多 4 张), 返回 27 位计数。"""
    counts = new_hand()
    slots = [s * 9 + r for s in suits for r in range(9)]
    for _ in range(n):
        avail = [i for i in slots if counts[i] < 4]
        if not avail:
            return None
        counts[rng.choice(avail)] += 1
    return counts


# ---------------------------------------------------------------- 两种打法
def play_flush(counts: list[int], dom: int, void: int, melds: int,
               rng: random.Random, cache: dict) -> int | None:
    """坚守清一色: 异色牌一律换掉, 全同色后按向听择优。返回在第几次摸牌时听牌。"""
    hand = counts[:]
    pool = make_pool(hand)
    off_suits = [s for s in (0, 1, 2) if s != dom and s != void]

    for k in range(1, MAX_DRAWS + 1):
        t = draw(pool, rng)
        if t < 0:
            return None
        if t // 9 == void:          # 缺门: 白摸一手
            continue
        hand[t] += 1

        # 还有异色牌 -> 优先清异色(它们永远帮不上清一色)
        off = [i for s in off_suits for i in range(s * 9, s * 9 + 9) if hand[i] > 0]
        if off:
            hand[off[0]] -= 1
        else:
            key = tuple(hand)
            best = cache.get(key)
            if best is None:
                best = (99, -1)
                for i in dom_range(dom):
                    if hand[i] <= 0:
                        continue
                    hand[i] -= 1
                    s = fast_shanten_hand(hand, melds, void)
                    hand[i] += 1
                    if s < best[0]:
                        best = (s, i)
                cache[key] = best
            hand[best[1]] -= 1
            if best[0] == 0:
                return k
    return None


def play_speed(counts: list[int], void: int, melds: int,
               rng: random.Random, cache: dict) -> int | None:
    """纯速度打法(对照组): 每步都打向听最优的牌, 不管花色。"""
    hand = counts[:]
    pool = make_pool(hand)

    for k in range(1, MAX_DRAWS + 1):
        t = draw(pool, rng)
        if t < 0:
            return None
        if t // 9 == void:
            continue
        hand[t] += 1

        key = tuple(hand)
        best = cache.get(key)
        if best is None:
            best = (99, -1)
            for i in range(27):
                if hand[i] <= 0 or i // 9 == void:
                    continue
                hand[i] -= 1
                s = fast_shanten_hand(hand, melds, void)
                hand[i] += 1
                if s < best[0]:
                    best = (s, i)
            cache[key] = best
        hand[best[1]] -= 1
        if best[0] == 0:
            return k
    return None


# ---------------------------------------------------------------- 采样
def gen_hand(n_dom: int, total: int, dom: int, void: int,
             rng: random.Random, want_sh: int, melds: int = 0) -> list[int] | None:
    off_suits = [s for s in (0, 1, 2) if s != dom and s != void]
    d = sample_tiles(n_dom, [dom], rng)
    if d is None:
        return None
    o = sample_tiles(total - n_dom, off_suits, rng) if total > n_dom else new_hand()
    if o is None:
        return None
    hand = [a + b for a, b in zip(d, o)]
    # 副露算固定面子, 条件必须用同一个基准, 否则 1 副露的格子会被采成"实际 0 向听"
    if fast_shanten_hand(hand, melds, void) != want_sh:
        return None
    return hand


def calibrate(melds: int, n_dom: int, want_sh: int, hands: int, playouts: int,
              seed: int, budget: int = 400_000) -> dict:
    rng = random.Random(seed)
    total = 13 - 3 * melds
    void = 2                      # 固定缺筒, 主花色取万(对称, 与具体花色无关)
    dom = 0
    caches = defaultdict(dict)

    got = 0
    tries = 0
    flush_hits: list[int | None] = []
    speed_hits: list[int | None] = []

    while got < hands and tries < budget:
        tries += 1
        h = gen_hand(n_dom, total, dom, void, rng, want_sh, melds)
        if h is None:
            continue
        got += 1
        for _ in range(playouts):
            flush_hits.append(play_flush(h, dom, void, melds, rng, caches["f"]))
            speed_hits.append(play_speed(h, void, melds, rng, caches["s"]))

    if not got:
        return {"melds": melds, "n_dom": n_dom, "sh": want_sh, "n": 0, "accept": 0.0}

    def curve(hits: list[int | None]) -> dict[int, float]:
        out = {}
        for k in (2, 4, 6, 8, 10, 12, 14, 16, 20):
            out[k] = round(sum(1 for x in hits if x is not None and x <= k) / len(hits), 4)
        return out

    return {
        "melds": melds,
        "n_dom": n_dom,
        "sh": want_sh,
        "n": len(flush_hits),
        "hands": got,
        "accept": round(got / max(1, tries), 4),
        "flush": curve(flush_hits),
        "speed": curve(speed_hits),
        "flush_ever": round(sum(1 for x in flush_hits if x is not None) / len(flush_hits), 4),
        "speed_ever": round(sum(1 for x in speed_hits if x is not None) / len(speed_hits), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hands", type=int, default=120, help="每个格子采多少手牌")
    ap.add_argument("--playouts", type=int, default=60, help="每手牌模拟多少次")
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--out", default="outputs/calib_flush_tenpai.json")
    ap.add_argument("--quick", action="store_true", help="只跑主表(闭门)")
    args = ap.parse_args()

    # (副露数, 主花色张数, 目标向听)
    grid = []
    for sh in (1, 2):
        for n in (10, 11, 12, 13):
            grid.append((0, n, sh))
    if not args.quick:
        for sh in (1, 2):
            for n in (7, 8, 9, 10):
                grid.append((1, n, sh))

    out = []
    t0 = time.time()
    for i, (m, n, sh) in enumerate(grid, 1):
        r = calibrate(m, n, sh, args.hands, args.playouts, args.seed + i)
        out.append(r)
        if r["n"]:
            f = r["flush"]
            print(f"[{i}/{len(grid)}] 副露{m} 主花色{n}张 {sh}向听  n={r['n']:>5}  "
                  f"清一色听牌 P(4巡)={f[4]:.3f} P(8巡)={f[8]:.3f} P(12巡)={f[12]:.3f} "
                  f"| 纯速度 P(8巡)={r['speed'][8]:.3f}  ({time.time() - t0:.0f}s)")
        else:
            print(f"[{i}/{len(grid)}] 副露{m} 主花色{n}张 {sh}向听  样本采不满, 跳过")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写入 {args.out}  用时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
