"""逐决策解释器: 重放牌局, 把目标策略每一次弃牌的 EV 分解摊开, 供人工审核。

为什么需要它:
    arena 只给最终得失, shadow_diff 只给分歧率, 两者都回答不了
    "这一手它为什么这么打""我要不要推翻它"。人工看对局时缺少的正是
    这一步到位的账本: 它把 16 个权重分别贡献了多少、候选之间差在哪。

输出:
    1) 控制台: 每副牌一段, 目标座位每个弃牌点的 top-N 候选与 EV 分解,
       并给争议决策打标签, 便于优先审核:
         narrow     top1 与 top2 差距 < --narrow, 随机性随时翻转, 不该当"正确"看
         abandon_fan 放弃了明显更高番的路线(ev_fan 差 >= --fan-gap)
         over_def   过度保守(offense 比最高者低 >= --def-gap, 却因防守被选中)
         dead_wait  选中的是死听(残局除外)
    2) JSON: 全量明细, 供后续批量筛选"最值得人看的局面"。

用法:
    python tools/explain_decisions.py --version v6_human_tactics --deals 20
    python tools/explain_decisions.py --version v5_unified_ev --deals 60 --only-contested
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.actions import ActionKind  # noqa: E402
from engine.game import Game  # noqa: E402
from assistant.recorder import PublicRecorder  # noqa: E402
from assistant.zoo import load_version  # noqa: E402
from tools.run_arena_tournament import next_actor  # noqa: E402

_PKG_MODS = (
    "adapters.from_engine",
    "counting",
    "danger",
    "discard_v2",
    "known_holdings",
    "opponent_read",
    "own_hand",
    "tiles",
    "winner_inference",
)


def _load_pkg(version: str) -> dict:
    """按版本动态载入 pkg 内部模块, 使同一工具能审 v3~v6 任一快照。"""
    mods = {}
    for name in _PKG_MODS:
        mods[name.split(".")[-1]] = importlib.import_module(f"assistant.zoo.{version}.pkg.{name}")
    mods["from_engine"] = mods["from_engine"]
    return mods


def _fmt(value, spec: str = "+.3f") -> str:
    """None 安全的数字格式化——部分候选未走防守分支, 相关字段为 None。"""
    if value is None:
        return "  n/a"
    try:
        return format(value, spec)
    except (TypeError, ValueError):
        return str(value)


_SUIT_CN = {"WAN": "万", "TIAO": "条", "BING": "筒", "TONG": "筒"}


def _suit_cn(suit) -> str:
    name = getattr(suit, "name", None) or str(suit)
    for key, cn in _SUIT_CN.items():
        if key in name.upper():
            return cn
    return name


def _hand_text(mods, hand) -> str:
    lbl = mods["tiles"].label
    parts = []
    for idx, cnt in enumerate(hand.counts):
        if cnt <= 0:
            continue
        parts.append(lbl(idx) if cnt == 1 else f"{lbl(idx)}x{cnt}")
    text = " ".join(parts)
    if hand.melds:
        melds = ["[" + "".join(lbl(t.index) for t in m.tiles) + "]" for m in hand.melds]
        text += "  副露:" + "".join(melds)
    return text


def _snapshot(mods, game, rec, actor: int, top_n: int) -> dict | None:
    """构造该座位可见状态, 复算一遍弃牌打分, 返回带分解的 top-N。"""
    try:
        state = mods["from_engine"].build_state(game.state, rec, actor)
        counts = mods["counting"].compute_counts(state)
        floors = mods["known_holdings"].swap_floors(state)
        winners = mods["winner_inference"].infer_winners(state, counts, floors=floors)
        opp_reads = mods["opponent_read"].read_all_opponents(state, floors)
        danger_rows, _ = mods["danger"].analyze_danger(
            state, counts, winners, floors, opponent_reads=opp_reads
        )
        hand = mods["own_hand"].build_own_hand(state)
        own_info, _ = mods["own_hand"].analyze_own_hand(
            state, counts, winners=winners, floors=floors, danger_rows=danger_rows, opp_reads=opp_reads
        )
        ranked = mods["discard_v2"].score_discard_candidates_v2(
            state,
            hand,
            counts,
            own_info["candidates"],
            danger_rows,
            opp_reads,
            config=mods["discard_v2"].DEFAULT_DISCARD_V2_CONFIG,
            floors=floors,
        )
    except Exception as exc:  # 解释器绝不该影响对局本身
        return {"error": f"{type(exc).__name__}: {exc}"}

    keep = ("index", "ev_score", "ev_offense", "ev_defense", "ev_fan",
            "ev_exp_dealin_loss", "shanten_after", "live", "ev_reason")
    top = [{k: c.get(k) for k in keep} for c in ranked[:top_n]]
    for item in top:
        item["tile"] = mods["tiles"].label(item["index"])
    return {
        "hand": _hand_text(mods, hand),
        "void_suit": _suit_cn(game.state.void_suits[actor]),
        "wall": len(game.state.wall),
        "n_candidates": len(ranked),
        "top": top,
    }


def _tag_contested(snap: dict, args) -> list[str]:
    top = snap.get("top") or []
    if len(top) < 2:
        return []
    tags: list[str] = []
    first, second = top[0], top[1]
    if (first["ev_score"] - second["ev_score"]) < args.narrow:
        tags.append("narrow")

    best_fan = max(t["ev_fan"] for t in top)
    if first["shanten_after"] > 0 and best_fan - first["ev_fan"] >= args.fan_gap:
        tags.append("abandon_fan")

    best_off = max(t["ev_offense"] for t in top)
    if best_off - first["ev_offense"] >= args.def_gap and first["ev_defense"] < 0:
        tags.append("over_def")

    if first["shanten_after"] == 0 and (first["live"] or 0) == 0 and snap["wall"] > 18:
        tags.append("dead_wait")
    return tags


def _play(version: str, mods, seed: int, dealer: int, seat: int, top_n: int, args) -> dict:
    target = load_version(version, stochastic=False, exact_swap_live=False)
    others = [load_version("v3_goodwait_read", stochastic=False, exact_swap_live=False) for _ in range(4)]
    lineup = list(others)
    lineup[seat] = target

    game = Game(seed=seed, dealer=dealer)
    game.reset()
    rec = PublicRecorder(game)

    decisions: list[dict] = []
    steps = 0
    while not game.state.finished and steps < 1000:
        actor = next_actor(game)
        if actor is None:
            break
        legal = game.legal_actions(actor)
        if actor == seat and game.state.phase == "play" and game.state.pending_discard is None:
            has_discard = any(a.kind is ActionKind.DISCARD for a in legal)
            if has_discard:
                snap = _snapshot(mods, game, rec, actor, top_n)
                if snap and "error" not in snap:
                    snap["tags"] = _tag_contested(snap, args)
                    snap["step"] = steps
                    decisions.append(snap)
                    pending = snap
                else:
                    pending = None
            else:
                pending = None
        else:
            pending = None

        act = lineup[actor].choose_from_game(game.state, rec, actor, legal)
        if pending is not None:
            pending["actual"] = str(act.kind)
            if act.kind is not ActionKind.DISCARD:
                pending["superseded_by"] = str(act.kind)
            elif act.tile is not None:
                pending["actual_tile"] = mods["tiles"].label(act.tile.index)
                pending["followed_top1"] = pending["actual_tile"] == pending["top"][0]["tile"]
        rec.step(actor, act)
        steps += 1

    st = game.state
    return {
        "seed": seed,
        "dealer": dealer,
        "seat": seat,
        "score": float(st.scores[seat]),
        "won": bool(st.won[seat]),
        "finished": bool(st.finished),
        "decisions": decisions,
    }


def _print_game(g: dict, limit: int) -> None:
    print(f"\n{'='*96}")
    print(f"seed={g['seed']} dealer={g['dealer']} 座位={g['seat']}  "
          f"结果 {g['score']:+.0f} 分 {'胡' if g['won'] else '未胡'}  "
          f"弃牌决策 {len(g['decisions'])} 次")
    shown = 0
    for d in g["decisions"]:
        if not d["tags"] and shown >= limit:
            continue
        tag = ("*" + "/".join(d["tags"])) if d["tags"] else ""
        print(f"\n  [step {d['step']}] 墙余 {d['wall']} 缺{str(d['void_suit'])}  {tag}")
        print(f"    手牌 {d['hand']}")
        for i, c in enumerate(d["top"]):
            mark = "→" if i == 0 else " "
            print(f"    {mark} {c['tile']:<3} ev={_fmt(c['ev_score'])}  "
                  f"攻{_fmt(c['ev_offense'])} 守{_fmt(c['ev_defense'])} "
                  f"番{_fmt(c['ev_fan'])} 炮险{_fmt(c['ev_exp_dealin_loss'], '.3f')} "
                  f"{_fmt(c['shanten_after'], '')}向听/{_fmt(c['live'], '')}张  {c['ev_reason']}")
        if d.get("superseded_by"):
            print(f"    （实际选择 {d['superseded_by']}，未按打分弃牌）")
        elif d.get("actual_tile"):
            print(f"    实际打出 {d['actual_tile']}"
                  + ("" if d.get("followed_top1") else "  ← 与 top1 不同(受控随机)"))
        shown += 1


def main() -> int:
    ap = argparse.ArgumentParser(description="逐决策 EV 分解解释器")
    ap.add_argument("--version", default="v6_human_tactics")
    ap.add_argument("--deals", type=int, default=20)
    ap.add_argument("--seed", type=int, default=70001)
    ap.add_argument("--top", type=int, default=3, help="每次决策展示前 N 个候选")
    ap.add_argument("--narrow", type=float, default=0.15, help="top1-top2 小于此值标记为近身决策")
    ap.add_argument("--fan-gap", type=float, default=0.30, help="放弃大牌路线的番值阈值")
    ap.add_argument("--def-gap", type=float, default=0.40, help="过度保守的进攻值阈值")
    ap.add_argument("--only-contested", action="store_true", help="控制台只打印带争议标签的局面")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    mods = _load_pkg(args.version)
    games = []
    for i in range(args.deals):
        seed = args.seed + i
        dealer = i % 4
        seat = i % 4
        games.append(_play(args.version, mods, seed, dealer, seat, args.top, args))

    total_dec = sum(len(g["decisions"]) for g in games)
    contested = [d for g in games for d in g["decisions"] if d["tags"]]
    tag_cnt: dict[str, int] = {}
    for d in contested:
        for t in d["tags"]:
            tag_cnt[t] = tag_cnt.get(t, 0) + 1
    off_top1 = sum(1 for g in games for d in g["decisions"]
                   if d.get("actual_tile") and not d.get("followed_top1"))

    print(f"\n版本 {args.version}  {len(games)} 副牌  {total_dec} 个弃牌决策")
    print(f"争议局面 {len(contested)} ({len(contested)/max(1,total_dec)*100:.1f}%)  "
          f"分布 {tag_cnt}")
    print(f"受控随机偏离 top1 {off_top1} 次 ({off_top1/max(1,total_dec)*100:.1f}%)")
    mean_score = sum(g["score"] for g in games) / max(1, len(games))
    win_rate = sum(1 for g in games if g["won"]) / max(1, len(games))
    print(f"目标座位: 场均 {mean_score:+.3f} 分  胡牌 {win_rate*100:.1f}%"
          f"  (对手全为 v3 确定性版, 仅作参照不作强弱结论)")

    for g in games:
        _print_game(g, limit=0 if args.only_contested else 2)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps({"version": args.version, "games": games, "tag_counts": tag_cnt},
                       ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        print(f"\n明细已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
