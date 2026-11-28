"""统计人机对局里「辅助器建议」与「你实际选择」的分歧。

数据来源: play/session.py 在你每次亲手做决定时写入 outputs/play/decisions.jsonl。
一条记录 = 一个由你亲自做的决定(只有一个合法选项的强制动作不记录)。

用法:
    python tools/review_player_divergences.py                     # 全部历史
    python tools/review_player_divergences.py --last 1            # 只看最新一个会话目录
    python tools/review_player_divergences.py --top 15 --out outputs/divergence_report.md
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "outputs" / "play" / "decisions.jsonl"

VERDICT_YES = {"建议明杠", "建议暗杠", "建议补杠", "强烈建议碰", "建议碰", "可碰"}


def _rows(path: Path, last: int | None) -> list[dict]:
    rows: list[dict] = []
    files = [path]
    if last is not None:
        dirs = sorted((path.parent).glob("20*"), reverse=True)[:last]
        files = [d / "decisions.jsonl" for d in dirs]
    for f in files:
        if not f.is_file():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _band(wall: int) -> str:
    if wall > 60:
        return "开局(墙>60)"
    if wall > 40:
        return "前巡(41-60)"
    if wall > 20:
        return "中盘(21-40)"
    if wall > 8:
        return "后盘(9-20)"
    return "残局(<=8)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, default=LOG)
    ap.add_argument("--last", type=int, default=None, help="只看最近 N 个会话目录")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rows = _rows(args.log, args.last)
    if not rows:
        print(f"还没有记录: {args.log} 不存在或为空。")
        return

    disc = [r for r in rows if r["advice"].get("type") == "discard"]
    tact = [r for r in rows if r["advice"].get("type") != "discard"]
    agree = [r for r in disc if r.get("agree")]
    diverge = [r for r in disc if r.get("agree") is False]
    gaps = [r["advice"]["ev_gap"] for r in diverge if r["advice"].get("ev_gap") is not None]

    L: list[str] = []
    L.append("# 人机决策分歧报告\n")
    L.append(f"- 记录: `{args.log}`")
    L.append(f"- 亲手决策 {len(rows)} 次（弃牌 {len(disc)}，碰杠胡等 {len(tact)}）")
    if disc:
        L.append(f"- 弃牌听辅助器的比例: **{len(agree)/len(disc)*100:.1f}%**（{len(agree)}/{len(disc)}）")
        L.append(f"- 分歧 {len(diverge)} 次，平均 EV 代价 **{st.mean(gaps):+.3f}**，中位 {st.median(gaps):+.3f}，最大 {max(gaps):+.3f}")
    L.append("")
    L.append("> EV 代价 = 辅助器首选 EV − 你实际打的 EV。正数表示按辅助器口径你亏了，负数表示你的选择在它的模型里更好（通常意味着它的模型漏了什么）。")
    L.append("")

    if gaps:
        L.append("## 分歧按阶段\n")
        L.append("| 阶段 | 次数 | 平均 EV 代价 | 最差 |")
        L.append("|---|---|---|---|")
        by = {}
        for r in diverge:
            if r["advice"].get("ev_gap") is None:
                continue
            by.setdefault(_band(int(r["wall"])), []).append(r["advice"]["ev_gap"])
        for band in ("开局(墙>60)", "前巡(41-60)", "中盘(21-40)", "后盘(9-20)", "残局(<=8)"):
            g = by.get(band)
            if not g:
                continue
            L.append(f"| {band} | {len(g)} | {st.mean(g):+.3f} | {max(g):+.3f} |")
        L.append("")

        worst = sorted([r for r in diverge if r["advice"].get("ev_gap") is not None], key=lambda r: -r["advice"]["ev_gap"])
        L.append(f"## EV 代价最大的 {args.top} 次\n")
        for i, r in enumerate(worst[: args.top], 1):
            adv, act = r["advice"], r["action"]
            L.append(f"### {i}. 第{r['hand_no']}局 seed{r['seed']} step{r['step']} 墙{r['wall']} 缺{r['void']} 代价 {adv['ev_gap']:+.3f}\n")
            L.append(f"手牌：`{r['hand']}`\n")
            L.append(f"- 你打：**{act['tile']}**（EV {adv.get('chosen_ev')}，排第 {adv.get('rank')}/{adv.get('candidates')}）")
            L.append(f"- 它要：**{adv['pick']}**（EV {adv.get('peak_ev')}）\n")
            L.append("| 牌 | EV | 攻 | 番 | 守 | 向听/进张 | 它的理由 |")
            L.append("|---|---|---|---|---|---|---|")
            for c in adv.get("top") or []:
                L.append(f"| {c['tile']} | {c['ev']:+.3f} | {c['offense']:+.3f} | {c['fan']:+.3f} | {c['defense']:+.3f} | {c['shanten']}/{c['live']} | {c.get('reason') or ''} |")
            L.append("")

    if tact:
        L.append("## 碰/杠/胡类决策\n")
        cnt = Counter(r["action"]["kind"] for r in tact)
        L.append("| 类型 | 次数 |")
        L.append("|---|---|")
        for k, v in cnt.most_common():
            L.append(f"| {k} | {v} |")
        L.append("")
        for r in tact[: args.top]:
            verdicts = r["advice"].get("verdicts") or []
            if not verdicts:
                continue
            L.append(f"- 第{r['hand_no']}局 step{r['step']} 你选了 **{r['action']['kind']} {r['action']['tile'] or ''}**；辅助器：" +
                     "；".join(f"{v['act']}{v['tile']}→{v['verdict']}" for v in verdicts[:3]))
        L.append("")

    text = "\n".join(L)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"写入 {args.out}")
    print(text)


if __name__ == "__main__":
    main()
