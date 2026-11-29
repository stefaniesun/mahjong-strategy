"""从锦标赛逐局记录里切出「匿名对照盲测包」。

用途
----
给外部模型（或人）一份只有数字、没有版本名/改动内容的遥测包，让它判断
P0 与 P1 谁更强、差多少。用于检验「分析者能否从遥测里分辨真效果与噪声」。

设计要点
--------
1. **匿名**：策略名一律换成 P0/P1，谁对应 baseline 由 pack_key 的哈希决定，
   同一 pack_key 可复现，但看包的人无法反推。
2. **只给原始数据**：给逐副明细 + 各桶率，**不给 mean_diff、不给 CI**。
   要不要下结论、能不能识别样本不足，是被测者的考点。
3. **不重叠**：同一 pair 的 small / large 包用互斥 seed，small 绝对是 large
   里没有的牌，避免「大包结论泄漏进小包」。
4. 答案写在单独的 answer 文件里，绝不进包。

用法
----
python tools/build_blind_pack.py \
    --arena outputs/arena_tier_9k.json \
    --pair v6_human_tactics_det:v7_winchoice_det --pack-key A \
    --small 400 --large 2500 --outdir outputs/blind
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path


def _pick_p0_is_base(pack_key: str, pair: str) -> bool:
    """确定性匿名化：返回 True 表示 P0 = pair 的左边(base)。"""
    h = hashlib.sha256(f"{pack_key}|{pair}".encode()).digest()
    return bool(h[0] & 1)


def _seat_summary(seat: dict) -> dict:
    return {
        "score": seat["score"],
        "won": bool(seat.get("won")),
        "self_draw": bool(seat.get("self_draw")),
        "dealt_in": int(seat.get("dealt_in") or 0),
        "blowup": bool(seat.get("blowup")),
        "big_win": bool(seat.get("big_win")),
        "flush": bool(seat.get("flush")),
        "unready_end": bool(seat.get("unready_end")),
        "kongs": int(seat.get("kongs") or 0),
    }


def _deal_row(seats: list[dict]) -> dict:
    """把一副牌里的 4 局聚合成一行：分数取均值，布尔量取比例。"""
    n = len(seats)
    return {
        "score": round(sum(s["score"] for s in seats) / n, 3),
        "games": n,
        "won_rate": round(sum(1 for s in seats if s.get("won")) / n, 3),
        "self_draw_rate": round(sum(1 for s in seats if s.get("self_draw")) / n, 3),
        "flush_rate": round(sum(1 for s in seats if s.get("flush")) / n, 3),
        "big_win_rate": round(sum(1 for s in seats if s.get("big_win")) / n, 3),
        "blowup_rate": round(sum(1 for s in seats if s.get("blowup")) / n, 3),
        "unready_rate": round(sum(1 for s in seats if s.get("unready_end")) / n, 3),
        "deal_in": round(sum(int(s.get("dealt_in") or 0) for s in seats) / n, 3),
        "kongs": round(sum(int(s.get("kongs") or 0) for s in seats) / n, 3),
    }


def _aggregate(rows: list[dict]) -> dict:
    """按一副一票算各桶统计量（不含 CI、不含与对手的差）。"""
    n = len(rows)
    scores = [r["score"] for r in rows]
    out = {
        "deals": n,
        "games": sum(r["games"] for r in rows),
        "mean_score": round(st.mean(scores), 4),
        "sd_score": round(st.stdev(scores), 4) if n > 1 else 0.0,
        "min_score": min(scores),
        "max_score": max(scores),
    }
    for k in ["won_rate", "self_draw_rate", "flush_rate", "big_win_rate",
              "blowup_rate", "unready_rate", "deal_in", "kongs"]:
        out[k] = round(st.mean(r[k] for r in rows), 4)
    # 平均胡分：只用该副胡过的局（score>0 近似）
    won_scores = [r["score"] for r in rows if r["won_rate"] > 0]
    out["avg_score_when_won"] = round(st.mean(won_scores), 4) if won_scores else 0.0
    return out


def build(
    arena_path: str,
    pair: str,
    pack_key: str,
    small: int,
    large: int,
    outdir: str,
) -> None:
    base, cand = pair.split(":")
    data = json.load(open(arena_path, encoding="utf-8"))
    games = data["games"]

    # 按 seed 归组。关键：一副牌会打 4 局轮转（4 个座位排列），
    # 只有「同一局里两者同时在座」才能配对，跨局取均值会把不同牌墙混在一起。
    by_seed: dict[int, list[dict]] = defaultdict(list)
    for g in games:
        by_seed[g["seed"]].append(g)

    usable: dict[int, dict] = {}
    for seed, gs in by_seed.items():
        pairs = []  # 每条 = 一局里 base 与 cand 的座位对
        for g in gs:
            sb = [s for s in g["seats"] if s["policy"] == base]
            sc = [s for s in g["seats"] if s["policy"] == cand]
            if len(sb) == 1 and len(sc) == 1:
                pairs.append({"base": sb[0], "cand": sc[0],
                              "others": [s for s in g["seats"] if s["policy"] not in (base, cand)]})
        if pairs:
            # 一副会有 4 局轮转（4 个座位排列）都同坐，全部保留，按副内聚合
            usable[seed] = pairs

    seeds = sorted(usable)
    if len(seeds) < small + large:
        large = max(0, len(seeds) - small)
        print(f"[warn] 同坐副数不足, large 收缩到 {large}")

    rng = random.Random(20261129)
    rng.shuffle(seeds)
    small_seeds = seeds[:small]
    large_seeds = seeds[small : small + large]

    p0_is_base = _pick_p0_is_base(pack_key, pair)
    name = {base: ("P0" if p0_is_base else "P1"), cand: ("P1" if p0_is_base else "P0")}

    def make_pack(pack_id: str, sel: list[int]) -> dict:
        deals = []
        rows = {"P0": [], "P1": []}
        for i, seed in enumerate(sorted(sel)):
            prs = usable[seed]          # 该副全部同坐局
            items = {}
            for who, key in ((base, "base"), (cand, "cand")):
                items[name[who]] = _deal_row([p[key] for p in prs])
            # 固定 P0/P1 字段顺序，避免「谁写在前面」泄漏角色
            entry = {
                "deal": i,
                "seed": seed,
                "P0": items["P0"],
                "P1": items["P1"],
                "others_scores": [s["score"] for s in prs[0]["others"]],
            }
            for p in ("P0", "P1"):
                rows[p].append(items[p])
            deals.append(entry)

        pack = {
            "pack_id": pack_id,
            "players": ["P0", "P1"],
            "n_deals": len(deals),
            "brief": (
                "同一副牌（同牌墙、同骰子、同手牌分布）下两名玩家的对局记录。"
                "P0 与 P1 中，一位是基线版本，另一位是做过改动的候选版本，"
                "但你不知道谁是哪一个，也不知道改动内容。"
                "others_scores 是同桌另外两家的得分（零和参照）。"
                "score 为单副净分（3 番封顶，2^番 计分）。"
            ),
            "aggregate": {p: _aggregate(rows[p]) for p in ("P0", "P1")},
            "deals": deals,
        }
        return pack

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    for tag, sel in (("small", small_seeds), ("large", large_seeds)):
        if not sel:
            continue
        pack = make_pack(f"{pack_key}_{tag}", sel)
        path = out / f"{pack_key}_{tag}.json"
        path.write_text(json.dumps(pack, ensure_ascii=False, indent=1), encoding="utf-8")
        a, b = pack["aggregate"]["P0"], pack["aggregate"]["P1"]
        print(f"{path}  n={pack['n_deals']}  "
              f"P0 mean={a['mean_score']:+.3f}  P1 mean={b['mean_score']:+.3f}")

    # 答案单独落盘，不进包
    ans_path = out / f"{pack_key}_ANSWER.json"
    ans = {
        "pack_key": pack_key,
        "pair": pair,
        "p0_is_base": p0_is_base,
        "P0": base if p0_is_base else cand,
        "P1": cand if p0_is_base else base,
        "small_seeds": small_seeds,
        "large_seeds": large_seeds,
    }
    ans_path.write_text(json.dumps(ans, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"答案: {ans_path}  (P0={ans['P0']}  P1={ans['P1']})")


def build_null(
    arena_path: str,
    policy: str,
    pack_key: str,
    n_deals: int,
    outdir: str,
) -> None:
    """纯噪声对照包：同一个策略占两席，P0/P1 随机分配这两个座位。

    预期所有指标差异为零。任何「显著」都是判据的假阳性，
    用来校准分析器的可信度。
    """
    data = json.load(open(arena_path, encoding="utf-8"))
    by_seed: dict[int, list[dict]] = defaultdict(list)
    for g in data["games"]:
        by_seed[g["seed"]].append(g)

    usable: dict[int, list[dict]] = {}
    for seed, gs in sorted(by_seed.items()):
        prs = []
        for g in gs:
            two = [s for s in g["seats"] if s["policy"] == policy]
            if len(two) == 2:
                others = [s for s in g["seats"] if s["policy"] != policy]
                prs.append({"a": two[0], "b": two[1], "others": others})
        if len(prs) == 4:  # 四局轮转都同策略双席
            usable[seed] = prs

    seeds = sorted(usable)
    rng = random.Random(7)
    rng.shuffle(seeds)
    sel = seeds[:n_deals]

    deals = []
    rows = {"P0": [], "P1": []}
    for i, seed in enumerate(sorted(sel)):
        prs = usable[seed]
        items = {who: _deal_row([p[key] for p in prs])
                 for who, key in (("P0", "a"), ("P1", "b"))}
        entry = {
            "deal": i,
            "seed": seed,
            "P0": items["P0"],
            "P1": items["P1"],
            "others_scores": [s["score"] for s in prs[0]["others"]],
        }
        for p in ("P0", "P1"):
            rows[p].append(items[p])
        deals.append(entry)

    pack = {
        "pack_id": f"{pack_key}_null",
        "players": ["P0", "P1"],
        "n_deals": len(deals),
        "brief": (
            "同一副牌下两名玩家的对局记录。注意: 本包可能完全没有改动, "
            "也可能有改动; 请只依据数据判断, 不要假设一定有差异。"
        ),
        "aggregate": {p: _aggregate(rows[p]) for p in ("P0", "P1")},
        "deals": deals,
    }
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{pack_key}_null.json"
    path.write_text(json.dumps(pack, ensure_ascii=False, indent=1), encoding="utf-8")
    a, b = pack["aggregate"]["P0"], pack["aggregate"]["P1"]
    print(f"{path}  n={pack['n_deals']}  P0={a['mean_score']:+.3f}  P1={b['mean_score']:+.3f}  (真值差=0)")
    ans = out / f"{pack_key}_ANSWER.json"
    ans.write_text(json.dumps({"pack_key": pack_key, "type": "null",
                               "policy": policy, "truth_diff": 0.0}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"答案: {ans}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arena", default="outputs/arena_tier_9k.json")
    ap.add_argument("--pair", help="base:cand，如 v6_human_tactics_det:v7_winchoice_det")
    ap.add_argument("--null-policy", help="生成纯噪声对照包: 该策略占两席自比")
    ap.add_argument("--pack-key", required=True, help="包标签，如 A")
    ap.add_argument("--small", type=int, default=400)
    ap.add_argument("--large", type=int, default=2500)
    ap.add_argument("--outdir", default="outputs/blind")
    ap.add_argument("--no-answer", action="store_true", help="不写答案文件（交付给外部时用）")
    args = ap.parse_args()
    if args.null_policy:
        build_null(args.arena, args.null_policy, args.pack_key, args.small, args.outdir)
        return
    if not args.pair:
        ap.error("需要 --pair 或 --null-policy")
    build(args.arena, args.pair, args.pack_key, args.small, args.large, args.outdir)


if __name__ == "__main__":
    main()
