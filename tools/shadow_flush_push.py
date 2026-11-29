"""影子测: 方案 A「0向听小胡 vs 1向听清一色」的线性判别会改多少决策、改在哪。

对照 w_flush_push=0(关) 与 1(开), 同一局面跑两遍比首选。
只关心三件事:
  1) 触发率: 多少比例的 0 向听决策会被改成"退一步博大";
  2) 落点: 改选是否只发生在"听小胡 -> 退1向听清一色", 有没有误伤别的;
  3) 差距: e_big / e_small 的分布, 是不是都过了线还留有余量。

    PYTHONPATH=. .venv/Scripts/python.exe tools/shadow_flush_push.py --deals 200
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from assistant import analyzer
from assistant import discard_v2 as dv
from assistant.adapters.from_engine import build_state
from assistant.recorder import PublicRecorder
from assistant.zoo import load_version
from engine.game import Game
from play.session import next_actor
from shadow_upgrade_weight import pick_info, use_config

from assistant.flush_odds import p_flush_tenpai
from assistant.own_hand import my_remaining_draws


def baseline_ratio(ast, rep: dict) -> tuple[float | None, float | None, int]:
    """不管有没有提拔, 都按方案 A 的口径算一遍 e_big/e_small, 用来定门槛。"""
    info = rep.get("own_info") or {}
    cands = info.get("candidates") or []
    small = next((c for c in cands if c["tile"] == info.get("discard_v2_pick")), None)
    if small is None or small["shanten_after"] != 0:
        return None, None, 0
    # 主花色总张数(暗牌 + 3 x 同色副露)
    tot = [0, 0, 0]
    from assistant.tiles import SUIT_ORDER, tidx
    for t in ast.own_hand:
        tot[SUIT_ORDER.index(t[-1])] += 1
    for m in ast.me.melds:
        tot[SUIT_ORDER.index(m.tile[-1])] += 3
    if ast.me.void_suit:
        tot[SUIT_ORDER.index(ast.me.void_suit)] = 0   # 缺门不可能是清一色主花色
    n_dom = max(tot)
    draws = my_remaining_draws(ast)
    p_ten = p_flush_tenpai(n_dom, 1, draws)
    if p_ten <= 0:
        return None, None, n_dom
    e_big = p_ten * 0.55 * 4
    p_small = min(0.95, float(small.get("p_before_end") or 0.0) * 1.25)
    score_small = float(2 ** int(small.get("max_fan") or 0))
    e_small = p_small * score_small
    return (e_big / e_small if e_small else None), p_ten, n_dom


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="v6_human_tactics")
    ap.add_argument("--deals", type=int, default=200)
    ap.add_argument("--seed-start", type=int, default=1_700_000)
    ap.add_argument("--examples", type=int, default=15)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "shadow_flush_push.json")
    args = ap.parse_args()

    off_cfg = dataclasses.replace(dv.DiscardV2Config(), w_flush_push=0.0)
    on_cfg = dv.DiscardV2Config()
    base = load_version(args.base, stochastic=False, exact_swap_live=False)

    n_tenpai = n_diff = 0
    ratios: list[float] = []
    p_tenpai_hist: list[float] = []
    shape = Counter()
    dom_hist = Counter()
    all_ratios: list[float] = []
    examples: list[dict] = []

    for i in range(args.deals):
        seed = args.seed_start + i
        game = Game(seed=seed, dealer=seed % 4)
        game.reset()
        rec = PublicRecorder(game)
        steps = 0
        while not game.state.finished and steps < 1200:
            actor = next_actor(game)
            if actor is None:
                break
            legal = game.legal_actions(actor)
            if actor == 0 and len(legal) > 1 and game.state.phase == "play":
                ast = build_state(game.state, rec, 0)
                use_config(off_cfg)
                rep_off = analyzer.analyze(ast).to_dict()
                a = pick_info(rep_off)
                use_config(on_cfg)
                rep_on = analyzer.analyze(ast).to_dict()
                b = pick_info(rep_on)
                if a and b:
                    n_tenpai += 1
                    r, p_ten, n_dom = baseline_ratio(ast, rep_off)
                    if r is not None:
                        all_ratios.append(round(r, 2))
                        dom_hist[n_dom] += 1
                    if a[0] != b[0]:
                        n_diff += 1
                        info = rep_on["own_info"]
                        e_big, e_small = info.get("flush_push_e") or (0.0, 1.0)
                        if e_small:
                            ratios.append(round(e_big / e_small, 2))
                        p_tenpai_hist.append(float(info.get("flush_push_p") or 0.0))
                        shape[f"向听{a[3]}->{b[3]} {a[1]}张->{b[1]}张"] += 1
                        if len(examples) < args.examples:
                            examples.append(
                                {
                                    "seed": seed,
                                    "wall": ast.wall_count,
                                    "hand": " ".join(sorted(ast.own_hand)),
                                    "old": {"tile": a[0], "sh": a[3], "live": a[1], "ev": round(a[2], 3)},
                                    "new": {"tile": b[0], "sh": b[3], "live": b[1], "ev": round(b[2], 3)},
                                    "note": info.get("flush_push"),
                                }
                            )
            act = base.choose_from_game(game.state, rec, actor, legal)
            rec.step(actor, act)
            steps += 1

    ratios.sort()
    all_ratios.sort()
    n_r = len(all_ratios)
    margin_hist = {
        str(m): (sum(1 for r in all_ratios if r >= m) / n_r if n_r else 0.0)
        for m in (1.0, 1.1, 1.2, 1.3, 1.5, 2.0)
    }
    report = {
        "candidate_ratios": all_ratios,
        "pass_rate_by_margin": margin_hist,
        "n_dom_hist": dict(dom_hist),
        "deals": args.deals,
        "tenpai_decisions": n_tenpai,
        "pick_changed": n_diff,
        "change_rate": round(n_diff / n_tenpai, 4) if n_tenpai else 0.0,
        "ratio_median": ratios[len(ratios) // 2] if ratios else None,
        "ratio_min": ratios[0] if ratios else None,
        "ratio_max": ratios[-1] if ratios else None,
        "p_tenpai_median": sorted(p_tenpai_hist)[len(p_tenpai_hist) // 2] if p_tenpai_hist else None,
        "shape": dict(shape),
        "examples": examples,
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{args.deals} 副牌, 0-向听决策 {n_tenpai} 次")
    print(f"改成『退一步博大』 {n_diff} 次 ({report['change_rate'] * 100:.2f}%)")
    if ratios:
        print(f"e_big/e_small 中位 {report['ratio_median']}  最小 {report['ratio_min']}  最大 {report['ratio_max']}")
        print(f"清一色听牌率 中位 {report['p_tenpai_median']:.2f}")
    print("改选形状:", dict(shape.most_common(6)))
    print(f"全部可博大局面 {n_r} 次, 各门槛通过率:",
          {m: f"{v * 100:.1f}%" for m, v in margin_hist.items()})
    print("主花色张数分布:", dict(sorted(dom_hist.items())))
    for e in examples[:6]:
        print(f"  seed {e['seed']} 墙{e['wall']} {e['hand']}")
        print(f"     {e['old']} -> {e['new']}  {e['note']}")


if __name__ == "__main__":
    main()
