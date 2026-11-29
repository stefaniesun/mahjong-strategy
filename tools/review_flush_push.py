"""实战复盘工具: 把 v8 每一次"为清一色退一步"的决策单独抓下来, 看结局对不对。

为什么需要它
------------
`flush_odds.p_flush_tenpai` 是蒙特卡洛标定出来的"做成清一色听牌"的概率, 但标定只算了
"坚守清一色"这一条路走到底的概率分布。真打的时候, 每一次博大的判据是

    E_big = P(做成听牌) x P(听牌后胡出) x 4 分  >  1.2 x E_small

这条式子成立与否, 只能靠**真实对局的结局**回头验:
  - 博了以后到底几成做成了清一色听牌(对标 p_tenpai 的预测值);
  - 做成听牌后到底几成真的胡了(对标 p_win_after_flush_tenpai = 0.55);
  - 博大的那些手, 平均得分是不是真的比"老实小胡"高。

抓取方式
--------
own_hand 里是函数内 `from .discard_v2 import score_discard_candidates_v2`, 每次调用重新
解析模块属性, 所以直接替换 `pkg.discard_v2.score_discard_candidates_v2` 就能旁路记录,
**不需要改动被测版本的一行代码**。

用法
----
    python tools/review_flush_push.py --deals 120 --workers 4 --out outputs/review_flush_push.json
"""
from __future__ import annotations

import argparse
import importlib
import json
import multiprocessing as mp
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant.recorder import PublicRecorder  # noqa: E402
from engine.game import Game  # noqa: E402
from play.session import next_actor  # noqa: E402
from policies.decision_boundary import choose_policy_action  # noqa: E402

PKG = "assistant.zoo.v8_flush_push.pkg"  # 可被 --version 覆盖
CUR: dict = {"seat": None}
RECORDS: list[dict] = []
_POLICIES: dict[str, object] = {}


def _install_hook() -> None:
    dv = importlib.import_module(f"{PKG}.discard_v2")
    if getattr(dv, "_review_hooked", False):
        return
    orig = dv.score_discard_candidates_v2

    def patched(*args, **kwargs):
        out = orig(*args, **kwargs)
        try:
            top = out[0] if out else None
            if top and top.get("ev_push"):
                note = top.get("ev_push_note") or ""
                m = re.search(r"听牌率(\d+)%", note)
                RECORDS.append(
                    {
                        "seat": CUR["seat"],
                        "tile": top.get("tile"),
                        "note": note,
                        "p_tenpai": (int(m.group(1)) / 100.0) if m else None,
                        "e_big": top.get("ev_push_e_big"),
                        "e_small": top.get("ev_push_e_small"),
                        "wall": getattr(args[0], "wall_count", None) if args else None,
                    }
                )
        except Exception:
            pass
        return out

    dv.score_discard_candidates_v2 = patched
    dv._review_hooked = True


def _init_worker(lineup: list[str], pkg: str) -> None:
    global PKG
    PKG = pkg
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from assistant.zoo import load_version, parse_zoo_spec

    _POLICIES.clear()
    for name in lineup:
        if name == "s3_plus":
            from policies.rule_policy_plus import PlusConfig, RulePlusPolicy

            _POLICIES[name] = RulePlusPolicy(PlusConfig.parse("all"))
            continue
        if name == "s3_rule":
            from policies.rule_policy import RulePolicy

            _POLICIES[name] = RulePolicy()
            continue
        parsed = parse_zoo_spec(name)
        if parsed is not None:
            ver, stoch = parsed
            _POLICIES[name] = load_version(ver, stochastic=stoch, exact_swap_live=False)
    _install_hook()


def _suits_of(hand) -> set[int]:
    suits = {i // 9 for i, c in enumerate(hand.counts) if c}
    for m in hand.melds:
        for t in m.tiles:
            suits.add(t.index // 9)
    return suits


def _play(args) -> dict:
    seed, dealer, lineup = args
    global RECORDS
    RECORDS = []
    game = Game(seed=seed, dealer=dealer)
    game.reset()
    rec = PublicRecorder(game)
    steps = 0
    while not game.state.finished and steps < 1000:
        actor = next_actor(game)
        if actor is None:
            break
        CUR["seat"] = actor
        pol = _POLICIES[lineup[actor]]
        if hasattr(pol, "choose_from_game"):
            act = pol.choose_from_game(game.state, rec, actor, game.legal_actions(actor))
        else:
            act = choose_policy_action(game.state, actor, pol).action
        rec.step(actor, act)
        steps += 1

    st = game.state
    seats = {}
    for p in range(4):
        seats[p] = {
            "policy": lineup[p],
            "score": float(st.scores[p]),
            "won": bool(st.won[p]),
            "flush": bool(st.won[p] and len(_suits_of(st.hands[p])) == 1),
        }
    return {"seed": seed, "dealer": dealer, "lineup": list(lineup), "seats": seats, "pushes": RECORDS}


def main() -> None:
    ap = argparse.ArgumentParser(description="v8 清一色博大决策的实战复盘")
    ap.add_argument("--deals", type=int, default=120)
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 4) // 3))
    ap.add_argument("--seed-start", type=int, default=770_000)
    ap.add_argument(
        "--lineup",
        default="v8_flush_push_det,v7_winchoice_det,v6_human_tactics_det,s3_plus",
        help="四家阵容(依次轮转, v8 会坐满四个位置)",
    )
    ap.add_argument("--version", default="v8_flush_push", help="被测版本目录名(assistant/zoo/<version>)")
    ap.add_argument("--out", type=Path, default=Path("outputs/review_flush_push.json"))
    args = ap.parse_args()

    global PKG
    PKG = f"assistant.zoo.{args.version}.pkg"
    lineup = [x.strip() for x in args.lineup.split(",") if x.strip()]
    assert len(lineup) == 4, "lineup 必须是 4 个策略"
    tasks = []
    for i in range(args.deals):
        seed = args.seed_start + i
        dealer = i % 4
        for rot in range(4):
            tasks.append((seed, dealer, lineup[-rot:] + lineup[:-rot]))

    print(f"复盘: {args.deals} 副牌 x 4 轮转 = {len(tasks)} 场, 阵容 {lineup}, workers={args.workers}")
    games = []
    with mp.Pool(args.workers, initializer=_init_worker, initargs=(lineup, PKG)) as pool:
        for k, g in enumerate(pool.imap_unordered(_play, tasks, chunksize=4), 1):
            games.append(g)
            if k % 50 == 0:
                print(f"  {k}/{len(tasks)} 场, 已抓博大决策 {sum(len(x['pushes']) for x in games)} 次", flush=True)

    # ---- 汇总 ----
    n_hands = len(games)
    TARGET = f"{args.version}_det"
    v8_games = [g for g in games if TARGET in g["lineup"]]
    push_games = [g for g in v8_games if any(p["seat"] == g["lineup"].index(TARGET) for p in g["pushes"])]

    rows = []
    for g in games:
        seat = g["lineup"].index(TARGET)
        pushes = [p for p in g["pushes"] if p["seat"] == seat]
        if not pushes:
            continue
        res = g["seats"][seat]
        rows.append(
            {
                "seed": g["seed"],
                "pushes": pushes,
                "won": res["won"],
                "flush": res["flush"],
                "score": res["score"],
            }
        )

    def rate(num, den):
        return round(num / den, 4) if den else 0.0

    n_push_hands = len(rows)
    summary = {
        "games": n_hands,
        "v8_hands": len(v8_games),
        "hands_with_push": n_push_hands,
        "push_rate_per_hand": rate(n_push_hands, len(v8_games)),
        "push_events": sum(len(r["pushes"]) for r in rows),
        "converted_flush_win": rate(sum(1 for r in rows if r["flush"]), n_push_hands),
        "converted_any_win": rate(sum(1 for r in rows if r["won"]), n_push_hands),
        "avg_score_push_hands": round(sum(r["score"] for r in rows) / n_push_hands, 4) if n_push_hands else 0.0,
        "avg_score_other_hands": None,
        "p_tenpai_mean": None,
    }
    others = []
    for g in v8_games:
        seat = g["lineup"].index(TARGET)
        if any(p["seat"] == seat for p in g["pushes"]):
            continue
        others.append(g["seats"][seat]["score"])
    if others:
        summary["avg_score_other_hands"] = round(sum(others) / len(others), 4)

    preds = [p["p_tenpai"] for r in rows for p in r["pushes"] if p["p_tenpai"] is not None]
    if preds:
        summary["p_tenpai_mean"] = round(sum(preds) / len(preds), 4)
        for lo, hi in ((0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01)):
            sub = [r for r in rows if any(lo <= (p["p_tenpai"] or -1) < hi for p in r["pushes"])]
            if sub:
                summary[f"bucket_{lo:.1f}_{hi:.1f}"] = {
                    "hands": len(sub),
                    "flush_win": rate(sum(1 for r in sub if r["flush"]), len(sub)),
                    "any_win": rate(sum(1 for r in sub if r["won"]), len(sub)),
                    "avg_score": round(sum(r["score"] for r in sub) / len(sub), 3),
                }

    print("\n============ v8 清一色博大 · 实战复盘 ============")
    print(f"v8 参战 {len(v8_games)} 手, 其中博大手 {n_push_hands} 手 ({summary['push_rate_per_hand']:.1%}),"
          f" 共 {summary['push_events']} 次决策")
    print(f"博大手结局: 清一色胡 {summary['converted_flush_win']:.1%} / 任意胡 {summary['converted_any_win']:.1%}"
          f" / 均分 {summary['avg_score_push_hands']:+.3f}")
    if summary["avg_score_other_hands"] is not None:
        print(f"对照(未博大手): 均分 {summary['avg_score_other_hands']:+.3f}")
    if summary["p_tenpai_mean"] is not None:
        print(f"标定预测 P(做成听牌) 均值 {summary['p_tenpai_mean']:.1%}")
    for k, v in summary.items():
        if k.startswith("bucket_"):
            print(f"  预测区间 {k[7:]} -> {v['hands']:4d} 手, 清一色胡 {v['flush_win']:.1%},"
                  f" 任意胡 {v['any_win']:.1%}, 均分 {v['avg_score']:+.3f}")

    payload = {"deals": args.deals, "lineup": lineup, "summary": summary, "rows": rows[:400]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"\n已保存 {args.out}")


if __name__ == "__main__":
    main()
