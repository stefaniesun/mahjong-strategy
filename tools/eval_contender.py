"""对单个参选版本做标准化评测: 粗筛 800 副 -> 精测 1 万副 -> 按晋级线给结论。

设计原则:
  - 只读: 不改任何版本档案、不改主线、不改 play/。是否把版本标 deprecated 由人决定。
  - 口径固定: 参照池固定为 v7 / v9 (一档) + v11_astra (二档参照), 保证历次结论可比。
  - 晋级线写死在这里, 与 docs/LLM_TASK_STRATEGY.md 第 7 章一致, 不因版本而放宽。

用法:
    python tools/eval_contender.py --version v11_qwen
    python tools/eval_contender.py --version v11_qwen --skip-screen
    python tools/eval_contender.py --version v11_qwen --precise-deals 3000 --workers 8
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 参照池: 前两个是一档基准, 第三个是二档参照物(清一色率高, 用于诊断"追大牌"倾向)
REFERENCE_POOL = ["v7_winchoice_det", "v9_flush_push_cal_det", "v11_astra_det"]
BASELINE = ["v7_winchoice_det", "v9_flush_push_cal_det"]

# 晋级线 (与任务书第 7 章一致)
PROMOTE = 0.06      # 与第一档配对差 >= +0.06 且显著 -> 晋级一档
TIER2 = -0.06       # <= -0.06 且显著 -> 二档
DEPRECATE = -0.12   # <= -0.12 且显著 -> 标废弃
SCREEN_CULL = -0.25  # 粗筛净分 <= -0.25 视为崩坏, 不进精测


def policy_name(version: str) -> str:
    return f"{version}_det"


def run_arena(*, deals: int, policies: list[str], out: Path, workers: int, seed: int) -> dict:
    cmd = [
        sys.executable, str(ROOT / "tools" / "run_arena_tournament.py"),
        "--deals", str(deals),
        "--policies", ",".join(policies),
        "--workers", str(workers),
        "--seed-start", str(seed),
        "--out", str(out),
    ]
    print(f"\n$ {' '.join(cmd[1:])}\n", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if proc.returncode != 0:
        raise SystemExit(f"锦标赛失败, 退出码 {proc.returncode}")
    return json.loads(out.read_text(encoding="utf-8"))


def board(summary: dict) -> list[dict]:
    return sorted(summary["leaderboard"], key=lambda r: -r["mean_score"])


def print_board(summary: dict, cand: str) -> None:
    print(f"{'策略':<26}{'净分':>9}{'±CI':>8}{'胡率':>8}{'自摸':>8}{'点炮':>8}{'清一色':>8}{'重赔':>8}")
    for r in board(summary):
        mark = " <<< 参选" if r["policy"] == cand else ""
        print(
            f"{r['policy']:<26}{r['mean_score']:>+9.3f}{r['ci95']:>8.3f}"
            f"{r['win_rate']:>8.1%}{r['self_draw_rate']:>8.1%}"
            f"{r['deal_in_per_game']:>8.3f}{r['flush_per_game']:>8.1%}"
            f"{r['blowup_rate']:>8.1%}{mark}"
        )


def pair_diffs(summary: dict, cand: str) -> dict[str, dict]:
    """返回 {对手: {diff, ci95, sig}} , 全部以 参选 - 对手 为正方向。"""
    out: dict[str, dict] = {}
    for a, row in summary.get("pairwise", {}).items():
        if a != cand:
            continue
        for b, v in row.items():
            out[b] = {"diff": v["diff"], "ci95": v["ci95"], "sig": v["sig"], "deals": v["deals"]}
    return out


def mechanisms(summary: dict) -> dict[str, dict]:
    return {r["policy"]: r for r in summary["leaderboard"]}


def verdict(diffs: dict[str, dict]) -> tuple[str, str]:
    """按晋级线给结论, 返回 (等级, 说明)。"""
    vs_base = [diffs.get(b) for b in BASELINE if diffs.get(b)]
    if not vs_base:
        return "未知", "缺基准对手的配对数据"
    worst = min(d["diff"] for d in vs_base)
    best = max(d["diff"] for d in vs_base)
    all_sig = all(d["sig"] for d in vs_base)
    if not all_sig:
        width = max(d["ci95"] for d in vs_base)
        return "不可分辨", (
            f"配对差 CI 覆盖 0(±{width:.3f}), 当前样本量只能分辨 ≥{width:.3f} 的差距; "
            "按并列处理, 不要凭这份结果下强弱结论"
        )
    if worst >= PROMOTE:
        return "晋级一档", f"与 v7/v9 配对差最低 {worst:+.3f} ≥ +{PROMOTE} 且显著"
    if best <= DEPRECATE:
        return "标废弃", f"与 v7/v9 配对差最高 {best:+.3f} ≤ {DEPRECATE} 且显著"
    if best <= TIER2:
        return "二档参照", f"与 v7/v9 配对差最高 {best:+.3f} ≤ {TIER2} 且显著, 可留作参照物"
    return "并列同档", f"与 v7/v9 配对差显著但落在 ±{PROMOTE} 内(最差 {worst:+.3f} / 最好 {best:+.3f}), 同档"


def main() -> None:
    ap = argparse.ArgumentParser(description="单个参选版本的标准化评测")
    ap.add_argument("--version", required=True, help="zoo 版本名, 如 v11_qwen")
    ap.add_argument("--screen-deals", type=int, default=800, help="粗筛副数(默认 800)")
    ap.add_argument("--precise-deals", type=int, default=10000, help="精测副数(默认 10000)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed-screen", type=int, default=900000)
    ap.add_argument("--seed-precise", type=int, default=910000)
    ap.add_argument("--skip-screen", action="store_true", help="跳过粗筛直接精测")
    ap.add_argument("--allow-deprecated", action="store_true")
    args = ap.parse_args()

    from assistant.zoo import get_manifest, is_deprecated, list_versions

    cand = policy_name(args.version)
    if args.version not in list_versions():
        raise SystemExit(f"版本不存在: {args.version} (现有: {', '.join(list_versions())})")
    if is_deprecated(args.version) and not args.allow_deprecated:
        raise SystemExit(f"{args.version} 已标记 deprecated, 如确需重测请加 --allow-deprecated")

    meta = get_manifest(args.version)
    print(f"参选: {args.version}   tier={meta.get('tier')}   status={meta.get('status', 'active')}")
    print(f"说明: {meta.get('note', '')[:110]}")

    pool = [cand] + [p for p in REFERENCE_POOL if p != cand]

    if not args.skip_screen:
        j = run_arena(deals=args.screen_deals, policies=pool,
                      out=ROOT / "outputs" / f"eval_{args.version}_screen.json",
                      workers=args.workers, seed=args.seed_screen)
        print(f"\n--- 粗筛 {args.screen_deals} 副 (分辨率 ±0.26, 只用来淘汰崩坏) ---")
        print_board(j["summary"], cand)
        me = mechanisms(j["summary"])[cand]
        if me["mean_score"] <= SCREEN_CULL:
            peers = [r for r in j["summary"]["leaderboard"] if r["policy"] != cand]
            avg_win = sum(r["win_rate"] for r in peers) / len(peers)
            avg_blow = sum(r["blowup_rate"] for r in peers) / len(peers)
            print(f"\n净分 {me['mean_score']:+.3f} <= {SCREEN_CULL}"
                  f" (胡率 {me['win_rate']:.1%} vs 池均 {avg_win:.1%},"
                  f" 重赔 {me['blowup_rate']:.1%} vs 池均 {avg_blow:.1%})")
            print("结论: 粗筛崩坏, 淘汰, 不进精测。")
            print("注意: 粗筛排名不作为依据, 只判崩坏。")
            return
        print("\n粗筛通过(未崩坏)。粗筛排名不代表水平, 继续精测。")

    j = run_arena(deals=args.precise_deals, policies=pool,
                  out=ROOT / "outputs" / f"eval_{args.version}_precise.json",
                  workers=args.workers, seed=args.seed_precise)
    s = j["summary"]
    print(f"\n=== 精测 {args.precise_deals} 副 / {s['total_games']} 局 ===")
    print_board(s, cand)

    diffs = pair_diffs(s, cand)
    print(f"\n{'对手':<26}{'配对差':>10}{'±CI':>8}{'显著':>6}{'同场副数':>10}")
    for b in REFERENCE_POOL:
        d = diffs.get(b)
        if not d:
            continue
        print(f"{b:<26}{d['diff']:>+10.3f}{d['ci95']:>8.3f}{'是' if d['sig'] else '否':>6}{d['deals']:>10}")

    me = mechanisms(s)[cand]
    ref = [mechanisms(s)[b] for b in BASELINE if b in mechanisms(s)]
    if ref:
        rw = sum(r["win_rate"] for r in ref) / len(ref)
        rb = sum(r["blowup_rate"] for r in ref) / len(ref)
        rf = sum(r["flush_per_game"] for r in ref) / len(ref)
        print(f"\n机制对比(vs 一档均值): 胡率 {me['win_rate'] - rw:+.1%}"
              f" | 重赔 {me['blowup_rate'] - rb:+.1%}"
              f" | 清一色 {me['flush_per_game'] - rf:+.1%}")

    level, why = verdict(diffs)
    print(f"\n>>> 判定: {level}")
    print(f"    {why}")

    out = ROOT / "outputs" / f"eval_{args.version}_summary.json"
    out.write_text(json.dumps({
        "version": args.version,
        "deals": args.precise_deals,
        "level": level,
        "reason": why,
        "leaderboard": s["leaderboard"],
        "pairwise_vs_candidate": diffs,
    }, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(f"\n摘要已存: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
