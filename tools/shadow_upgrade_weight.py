"""影子测: 把「听牌期换听改良红利」的权重调小后, 有多少 0 向听决策会改选, 方向对不对。

改良红利(w_tenpai_upgrade)当前 0.16; 用户实测某局认为它压过了"多一张听口", 故试 0.09。
本工具不改任何默认值, 只在内存里替换 config, 逐局面跑两遍比较首选。

    PYTHONPATH=. .venv/Scripts/python.exe tools/shadow_upgrade_weight.py --deals 200 --new 0.09
"""
from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant import analyzer
from assistant import discard_v2 as dv
from assistant.adapters.from_engine import build_state
from assistant.recorder import PublicRecorder
from assistant.zoo import load_version
from engine.game import Game
from play.session import next_actor


def use_config(cfg: dv.DiscardV2Config) -> None:
    """把 config 默认值换掉, 所有不显式传 config 的调用方都会跟着变。"""
    for fn in (dv.score_discard_candidates_v2, dv.evaluate_hand_ev_state):
        params = list(inspect.signature(fn).parameters)
        if fn.__kwdefaults__ and "config" in fn.__kwdefaults__:
            fn.__kwdefaults__["config"] = cfg
        else:
            defaults = list(fn.__defaults__ or ())
            pos = params.index("config") - (len(params) - len(defaults))
            defaults[pos] = cfg
            fn.__defaults__ = tuple(defaults)


def pick_info(rep: dict) -> tuple[str, int, float, int] | None:
    info = rep.get("own_info") or {}
    if info.get("mode") != "discard":
        return None
    cands = info.get("candidates") or []
    if not any(c["shanten_after"] == 0 and c["live"] > 0 for c in cands):
        return None
    pick = info.get("discard_v2_pick")
    row = next((c for c in cands if c["tile"] == pick), None)
    if row is None:
        return None
    return pick, row["live"], row["ev_score"], row["shanten_after"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="v6_human_tactics")
    ap.add_argument("--deals", type=int, default=200)
    ap.add_argument("--seed-start", type=int, default=1_500_000)
    ap.add_argument("--new", type=float, default=0.09, help="新的 w_tenpai_upgrade")
    ap.add_argument("--examples", type=int, default=12)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "shadow_upgrade_weight.json")
    args = ap.parse_args()

    old_cfg = dv.DiscardV2Config()
    new_cfg = dataclasses.replace(old_cfg, w_tenpai_upgrade=args.new)
    base = load_version(args.base, stochastic=False, exact_swap_live=False)

    n_tenpai = n_diff = n_wider = n_narrower = n_shanten_lost = 0
    ev_delta: list[float] = []
    examples: list[dict] = []
    diff_hist: dict[str, int] = {}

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
                use_config(old_cfg)
                a = pick_info(analyzer.analyze(ast).to_dict())
                use_config(new_cfg)
                b = pick_info(analyzer.analyze(ast).to_dict())
                if a and b:
                    n_tenpai += 1
                    if a[0] != b[0]:
                        n_diff += 1
                        ev_delta.append(round(b[2] - a[2], 3))
                        same_sh = a[3] == b[3]
                        if not same_sh:
                            n_shanten_lost += 1
                        key = f"向听{a[3]}->{b[3]} {a[1]}张->{b[1]}张"
                        diff_hist[key] = diff_hist.get(key, 0) + 1
                        if same_sh and b[1] > a[1]:
                            n_wider += 1
                        elif same_sh and b[1] < a[1]:
                            n_narrower += 1
                        if len(examples) < args.examples:
                            examples.append(
                                {
                                    "seed": seed,
                                    "wall": ast.wall_count,
                                    "hand": list(ast.own_hand),
                                    "old": {"tile": a[0], "live": a[1], "ev": round(a[2], 3)},
                                    "new": {"tile": b[0], "live": b[1], "ev": round(b[2], 3)},
                                }
                            )
            act = base.choose_from_game(game.state, rec, actor, legal)
            rec.step(actor, act)
            steps += 1

    ev_delta.sort()
    med = ev_delta[len(ev_delta) // 2] if ev_delta else 0.0
    report = {
        "base": args.base,
        "deals": args.deals,
        "w_old": old_cfg.w_tenpai_upgrade,
        "w_new": args.new,
        "tenpai_decisions": n_tenpai,
        "pick_changed": n_diff,
        "change_rate": n_diff / n_tenpai if n_tenpai else 0.0,
        "changed_to_wider": n_wider,
        "changed_to_narrower": n_narrower,
        "changed_lost_shanten": n_shanten_lost,
        "live_delta_hist": diff_hist,
        "ev_delta_median": med,
        "ev_delta_mean": round(sum(ev_delta) / len(ev_delta), 3) if ev_delta else 0.0,
        "examples": examples,
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{args.deals} 副牌, 0-向听决策 {n_tenpai} 次")
    print(f"改选 {n_diff} 次 ({report['change_rate'] * 100:.2f}%)  同向听: 更宽 {n_wider} / 更窄 {n_narrower} / 放弃听牌 {n_shanten_lost}")
    print(f"EV 差 中位 {med:+.3f}  均值 {report['ev_delta_mean']:+.3f}")
    print("改选分布(旧张数->新张数):", dict(sorted(diff_hist.items(), key=lambda kv: -kv[1])[:8]))
    for e in examples[:5]:
        print(f"  seed {e['seed']} 墙{e['wall']} {''.join(e['hand'])}: {e['old']} -> {e['new']}")


if __name__ == "__main__":
    main()
