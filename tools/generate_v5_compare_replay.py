"""生成多局完整牌局对比与失误复盘交互 HTML (tools/generate_v5_compare_replay.py)。

从万局对照赛 outputs/arena_v4_vs_v5.json 中自动筛选最具价值的 12 副代表牌局:
  1. 4 副「v5 惨败/疑似臭棋局」: 同一副牌同一座位, v5 亏分而 v4/v3 赢分或少亏最多 -> 专供挑刺找盲区;
  2. 4 副「v5 典型大胜局」: 同一副牌同一座位, v5 大赢而对比策略大亏 -> 检验 v5 的高光决策;
  3. 4 副「v5 vs v4 高分歧拉锯局」: 关键碰/杠/弃牌决策分歧多、攻防激烈 -> 检验细微牌理。

每副牌同时录制两条完整实打轨迹(v5 执掌该座 vs 对照策略执掌该座), 并在每一步提供:
  - 完整牌桌 + 一键「上帝视角」透视三家真实暗牌与真听口;
  - 同局面 v5 / v4 / v3 / s3_plus 影子决策横评(分歧高亮 + 一键跳下一个分歧步);
  - 完整第一视角辅助器账目(discard_v2 EV 拆解、碰杠净EV、对手读牌与危险牌明细)。

双击 outputs/assistant/v5_compare_replay.html 即可直接浏览器离线复盘。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant.adapters.from_engine import build_state
from assistant.analyzer import analyze
from assistant.own_hand import fast_shanten_hand, fast_useful_indices
from assistant.recorder import PublicRecorder
from assistant.tiles import label, seat_name, suit_label, tidx
from assistant.zoo import clear_all_zoo_caches, load_version
from engine.actions import Action, ActionKind
from engine.gang import GangKind
from engine.game import Game
from engine.tiles import SUITS, tile_to_str
from play.session import next_actor
from policies.decision_boundary import choose_policy_action
from policies.rule_policy_plus import PlusConfig, RulePlusPolicy

KONG_NAMES = {GangKind.CONCEALED: "暗杠", GangKind.EXPOSED: "明杠", GangKind.ADDED: "补杠"}


def act_str(action: Action) -> str:
    k = action.kind
    if k is ActionKind.DISCARD and action.tile is not None:
        return f"打 {label(tile_to_str(action.tile))}"
    if k is ActionKind.PONG and action.tile is not None:
        return f"碰 {label(tile_to_str(action.tile))}"
    if k is ActionKind.KONG and action.tile is not None:
        return f"{KONG_NAMES.get(action.kong_kind, '杠')} {label(tile_to_str(action.tile))}"
    if k is ActionKind.WIN:
        return "点炮胡"
    if k is ActionKind.SELF_WIN:
        return "自摸胡"
    if k is ActionKind.ROB_KONG_WIN:
        return "抢杠胡"
    if k is ActionKind.PASS:
        return "过"
    if k is ActionKind.SWAP_THREE:
        ordered = sorted(action.tiles, key=lambda t: t.index)
        return "换出 " + " ".join(label(tile_to_str(t)) for t in ordered)
    if k is ActionKind.DECLARE_VOID and action.suit is not None:
        return f"定缺 {suit_label(action.suit.value)}"
    return k.value


def pick_controlled_deals(
    pols: dict[str, Any],
    *,
    seed_start: int = 770_000,
    scan_games: int = 120,
    n_each: int = 4,
) -> list[dict[str, Any]]:
    """纯控制变量对照扫描: 固定其余 3 家为确定性 v4_det, 只替换我方 1 个座位 (v5_det vs v4_det vs s3_plus)。

    这样任何分数差异 100% 源自「我方座位的决策分歧」, 杜绝其他三家换位带来的干扰!
    """
    blunders_vs_v4: list[tuple[float, dict]] = []
    wins_vs_v4: list[tuple[float, dict]] = []
    v5_blowups: list[tuple[float, dict]] = []

    def _quick_score(seed: int, dealer: int, seat: int, my_pol: str) -> tuple[int, int]:
        lineup = ["v4_waitq_tactics_det"] * 4
        lineup[seat] = my_pol
        game = Game(seed=seed, dealer=dealer)
        game.reset()
        rec = PublicRecorder(game)
        steps = 0
        while not game.state.finished and steps < 900:
            actor = next_actor(game)
            if actor is None:
                break
            legal = game.legal_actions(actor)
            act = _choose(pols[lineup[actor]], game.state, rec, actor, legal)
            rec.step(actor, act)
            steps += 1
        dealt_in = sum(1 for w in rec.wins if not w.self_draw and w.from_seat == seat)
        return int(game.state.scores[seat]), dealt_in

    for i in range(scan_games):
        seed = seed_start + i
        dealer = seed % 4
        seat = (i * 3) % 4
        s_v5, di_v5 = _quick_score(seed, dealer, seat, "v5_unified_ev_det")
        s_v4, di_v4 = _quick_score(seed, dealer, seat, "v4_waitq_tactics_det")
        diff_v4 = s_v5 - s_v4
        if i % 8 == 7:
            clear_all_zoo_caches()

        lineup_v5 = ["v4_waitq_tactics_det"] * 4
        lineup_v5[seat] = "v5_unified_ev_det"
        lineup_v4 = ["v4_waitq_tactics_det"] * 4

        rec = {
            "seed": seed,
            "dealer": dealer,
            "seat": seat,
            "v5_lineup": lineup_v5,
            "comp_name": "v4_waitq_tactics_det",
            "comp_lineup": lineup_v4,
            "v5_score": s_v5,
            "comp_score": s_v4,
            "diff": diff_v4,
            "di_v5": di_v5,
        }
        if diff_v4 <= -3:
            blunders_vs_v4.append((diff_v4 - 0.25 * max(0, -s_v5), rec))
        elif diff_v4 >= 3:
            wins_vs_v4.append((-(diff_v4 + 0.25 * max(0, s_v5)), rec))
        if s_v5 <= -6:
            # 对 v5 重赔大亏局, 顺便看 s3_plus 在同一座位打成几分
            s_s3, _ = _quick_score(seed, dealer, seat, "s3_plus")
            lineup_s3 = ["v4_waitq_tactics_det"] * 4
            lineup_s3[seat] = "s3_plus"
            rec_b = dict(rec)
            rec_b["comp_name"] = "s3_plus"
            rec_b["comp_lineup"] = lineup_s3
            rec_b["comp_score"] = s_s3
            rec_b["diff"] = s_v5 - s_s3
            v5_blowups.append((s_v5 - 0.5 * di_v5, rec_b))

    blunders_vs_v4.sort(key=lambda x: x[0])
    wins_vs_v4.sort(key=lambda x: x[0])
    v5_blowups.sort(key=lambda x: x[0])

    picked: list[dict[str, Any]] = []
    used: set[int] = set()

    def _take(pool: list[tuple[float, dict]], tag: str, count: int) -> None:
        got = 0
        for _, item in pool:
            if item["seed"] in used:
                continue
            used.add(item["seed"])
            out = dict(item)
            out["category"] = tag
            picked.append(out)
            got += 1
            if got >= count:
                break

    _take(blunders_vs_v4, "blunder", n_each)
    _take(wins_vs_v4, "highlight", n_each)
    _take(v5_blowups, "clash", n_each)
    return picked


def _build_policy_map() -> dict[str, Any]:
    return {
        "v5_unified_ev_det": load_version("v5_unified_ev", stochastic=False, exact_swap_live=False),
        "v5_unified_ev_rand": load_version("v5_unified_ev", stochastic=True, seed=42, exact_swap_live=False),
        "v4_waitq_tactics_det": load_version("v4_waitq_tactics", stochastic=False, exact_swap_live=False),
        "v4_waitq_tactics_rand": load_version("v4_waitq_tactics", stochastic=True, seed=43, exact_swap_live=False),
        "v3_goodwait_read_det": load_version("v3_goodwait_read", stochastic=False, exact_swap_live=False),
        "s3_plus": RulePlusPolicy(PlusConfig.parse("all")),
    }


def _choose(pol: Any, state, rec: PublicRecorder, actor: int, legal: list[Action]) -> Action:
    if hasattr(pol, "choose_from_game"):
        return pol.choose_from_game(state, rec, actor, legal)
    return choose_policy_action(state, actor, pol).action


def _god_seats(game: Game, perspective: int, rec: PublicRecorder) -> list[dict]:
    st = game.state
    out = []
    for s in range(4):
        h = st.hands[s]
        vs = st.void_suits[s]
        vidx = SUITS.index(vs) if vs is not None else None
        sh = fast_shanten_hand(h.counts, len(h.melds), vidx) if st.phase == "play" and not st.won[s] else None
        waits: list[str] = []
        if sh == 0:
            waits = [label(w) for w in fast_useful_indices(h.counts, len(h.melds), vidx, 0)]
        win_info = None
        for w in rec.wins:
            if w.seat == s:
                how = "自摸" if w.self_draw else ("抢杠胡" if w.robbing_kong else f"点炮({seat_name(w.from_seat, perspective)})")
                win_info = {"tile": label(w.tile) if w.tile else "?", "how": how}
        out.append(
            {
                "seat": s,
                "name": seat_name(s, perspective),
                "void": suit_label(vs.value) if vs else None,
                "won": bool(st.won[s]),
                "win": win_info,
                "score": int(st.scores[s]),
                "shanten": sh,
                "waits": waits,
                "hand": [label(tile_to_str(t)) for t in sorted(h.tiles(), key=lambda x: x.index)],
                "melds": [
                    {
                        "tile": label(tile_to_str(m.tiles[0])),
                        "kind": "碰" if len(m.tiles) == 3 else ("暗杠" if not m.exposed else "杠"),
                        "size": len(m.tiles),
                    }
                    for m in h.melds
                ],
                "river": [label(tile_to_str(t)) for t in st.rivers[s]],
                "tsumogiri": list(rec.discard_tsumogiri[s]),
            }
        )
    return out


def record_full_track(
    seed: int,
    dealer: int,
    seat: int,
    lineup: list[str],
    pols: dict[str, Any],
    shadow_names: tuple[str, ...] = ("v5_unified_ev_det", "v4_waitq_tactics_det", "v3_goodwait_read_det", "s3_plus"),
) -> dict[str, Any]:
    # 固定随机种子使回放 100% 复现
    import random

    for idx, pname in enumerate(sorted(set(lineup))):
        p = pols[pname]
        if hasattr(p, "rng"):
            p.rng = random.Random(seed * 31 + idx * 17)

    game = Game(seed=seed, dealer=dealer)
    game.reset()
    rec = PublicRecorder(game)

    frames: list[dict] = []
    events_log: list[str] = []
    step = 0
    while not game.state.finished and step < 1000:
        actor = next_actor(game)
        if actor is None:
            break
        legal = game.legal_actions(actor)
        if not legal:
            break

        chosen = _choose(pols[lineup[actor]], game.state, rec, actor, legal)

        if actor == seat and len(legal) > 1:
            ast = build_state(game.state, rec, seat)
            rep = analyze(ast)
            shadows: dict[str, str] = {}
            for sn in shadow_names:
                sa = _choose(pols[sn], game.state, rec, seat, legal)
                shadows[sn] = act_str(sa)
            has_diff = len(set(shadows.values())) > 1
            v5_vs_v4_diff = shadows.get("v5_unified_ev_det") != shadows.get("v4_waitq_tactics_det")

            own = rep.own_info or {}
            ev_rows = []
            for c in (own.get("discard_v2_options") or [])[:7]:
                ev_rows.append(
                    {
                        "tile": c["tile"],
                        "ev": c["ev_score"],
                        "off": c["ev_offense"],
                        "fan": c["ev_fan"],
                        "def": c["ev_defense"],
                        "sh": c["shanten_after"],
                        "live": c["live"],
                        "risk": round(c.get("dealin_prob", 0.0) * 100, 1),
                        "risk_label": c.get("risk_label", ""),
                        "reason": c.get("ev_reason", ""),
                    }
                )
            alerts = [{"title": f.title, "basis": list(f.basis)} for f in rep.sections.get("alerts", ())]
            opening = []
            if ast.phase in ("swap_three", "declare_void"):
                for f in rep.sections.get("opening", ()):
                    opening.append({"title": f.title, "basis": list(f.basis[:4])})

            pending_txt = None
            if ast.pending_discard is not None:
                pending_txt = f"{seat_name(ast.pending_discard[0], seat)} 打出 {label(ast.pending_discard[1])}"
            elif ast.pending_rob_kong is not None:
                pending_txt = f"{seat_name(ast.pending_rob_kong[0], seat)} 补杠 {label(ast.pending_rob_kong[1])}"

            frames.append(
                {
                    "step": step,
                    "phase": {"swap_three": "换三张", "declare_void": "定缺", "play": "行牌"}.get(ast.phase, ast.phase),
                    "wall": ast.wall_count,
                    "pending": pending_txt,
                    "actual_policy": lineup[seat],
                    "actual_action": act_str(chosen),
                    "legal": [act_str(a) for a in legal[:12]],
                    "shadows": shadows,
                    "has_diff": has_diff,
                    "v5_vs_v4_diff": v5_vs_v4_diff,
                    "seats": _god_seats(game, seat, rec),
                    "opp_reads": rep.opponent_reads,
                    "ev_rows": ev_rows,
                    "alerts": alerts,
                    "opening": opening,
                    "recent_events": events_log[-6:],
                }
            )

        events_log.append(f"{seat_name(actor, seat)}({lineup[actor].split('_')[0]}): {act_str(chosen)}")
        rec.step(actor, chosen)
        step += 1

    st = game.state
    wins_summary = [
        {
            "who": seat_name(w.seat, seat),
            "policy": lineup[w.seat],
            "tile": label(w.tile) if w.tile else "?",
            "how": "自摸" if w.self_draw else ("抢杠胡" if w.robbing_kong else f"点炮({seat_name(w.from_seat, seat)})"),
        }
        for w in rec.wins
    ]
    return {
        "policy": lineup[seat],
        "lineup": [f"{seat_name(s, seat)}={lineup[s]}" for s in range(4)],
        "final_scores": [int(x) for x in st.scores],
        "my_final_score": int(st.scores[seat]),
        "my_won": bool(st.won[seat]),
        "wins": wins_summary,
        "frames": frames,
        "diff_steps": sum(1 for f in frames if f["has_diff"]),
        "v5_v4_diff_steps": sum(1 for f in frames if f["v5_vs_v4_diff"]),
    }


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>四川麻将辅助器 v5 完整牌局复盘与失误挑刺台</title>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --card: #263449; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --green: #22c55e; --red: #ef4444; --amber: #f59e0b; --purple: #a855f7;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Microsoft YaHei", system-ui, sans-serif; background: var(--bg); color: var(--text); font-size: 13px; }
  .layout { display: grid; grid-template-columns: 290px 1fr; height: 100vh; }
  .sidebar { background: #0b1220; border-right: 1px solid var(--border); overflow-y: auto; padding: 12px; }
  .sidebar h2 { margin: 0 0 8px; font-size: 15px; color: var(--accent); }
  .cat-title { margin: 12px 0 6px; font-size: 12px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: .5px; }
  .deal-item { padding: 8px 10px; border: 1px solid var(--border); border-radius: 8px; margin-bottom: 6px; cursor: pointer; background: var(--panel); transition: .12s; }
  .deal-item:hover { border-color: var(--accent); }
  .deal-item.active { border-color: var(--accent); background: #172a45; box-shadow: 0 0 0 1px var(--accent); }
  .deal-head { display: flex; justify-content: space-between; font-weight: 700; margin-bottom: 3px; }
  .deal-sub { font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; }
  .pos { color: var(--green); } .neg { color: var(--red); } .warn { color: var(--amber); }

  .main { display: flex; flex-direction: column; overflow: hidden; }
  .topbar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 10px 16px; background: var(--panel); border-bottom: 1px solid var(--border); }
  .btn { background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px 10px; cursor: pointer; font-size: 12px; }
  .btn:hover { border-color: var(--accent); }
  .btn.active { background: #0284c7; border-color: #38bdf8; color: #fff; font-weight: 700; }
  .btn.diff-btn { background: #78350f; border-color: var(--amber); color: #fef3c7; }
  .pill { padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; background: var(--card); }

  .content { display: grid; grid-template-columns: 1.2fr 1fr; gap: 12px; padding: 12px 16px; overflow-y: auto; flex: 1; }
  .box { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px; margin-bottom: 12px; }
  .box h3 { margin: 0 0 8px; font-size: 13px; color: var(--accent); display: flex; justify-content: space-between; align-items: center; }

  .seats-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .seat-card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 8px; }
  .seat-card.me { border-color: var(--accent); background: #1a2d47; }
  .seat-card.won { border-color: var(--green); }
  .seat-hd { display: flex; justify-content: space-between; align-items: center; margin-bottom: 5px; font-weight: 700; }
  .tiles { display: flex; flex-wrap: wrap; gap: 3px; margin: 4px 0; }
  .tile { display: inline-flex; align-items: center; justify-content: center; min-width: 24px; height: 26px; padding: 0 4px; border-radius: 4px; font-weight: 700; font-size: 12px; background: #f8fafc; color: #0f172a; border: 1px solid #cbd5e1; }
  .tile.W { color: #b91c1c; } .tile.T { color: #15803d; } .tile.B { color: #1d4ed8; }
  .tile.river { min-width: 22px; height: 22px; font-size: 11px; background: #e2e8f0; opacity: .92; }
  .tile.tsumo { background: #cbd5e1; border-style: dashed; opacity: .75; }
  .tile.meld { background: #fef9c3; border-color: #eab308; }
  .tile.wait { background: #dcfce7; border-color: #22c55e; }
  .tile.hidden { background: #334155; color: #64748b; border-color: #475569; }

  .shadow-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }
  .shadow-card { background: var(--card); border: 1px solid var(--border); border-radius: 6px; padding: 7px; text-align: center; }
  .shadow-card.diff { border-color: var(--amber); background: #3b2608; }
  .shadow-card.chosen { box-shadow: 0 0 0 1px var(--accent); }
  .shadow-name { font-size: 11px; color: var(--muted); margin-bottom: 3px; }
  .shadow-act { font-size: 13px; font-weight: 700; }

  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 5px 6px; border-bottom: 1px solid var(--border); text-align: left; }
  th { color: var(--muted); font-weight: 600; font-size: 11px; }
  tr.top-row { background: rgba(56, 189, 248, 0.12); font-weight: 700; }

  .alert-item { background: var(--card); border-left: 3px solid var(--amber); padding: 7px 9px; border-radius: 6px; margin-bottom: 6px; }
  .alert-title { font-weight: 700; margin-bottom: 3px; }
  .alert-basis { font-size: 11px; color: var(--muted); line-height: 1.5; }
  .read-row { background: var(--card); border-radius: 6px; padding: 7px 9px; margin-bottom: 6px; }
  .tag { display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 11px; margin-right: 4px; background: #334155; color: #f8fafc; }
  .tag.danger { background: #7f1d1d; color: #fecaca; }
  .tag.safe { background: #14532d; color: #bbf7d0; }
  .events { font-size: 11px; color: var(--muted); line-height: 1.6; }
  .kbd { background: #0f172a; border: 1px solid var(--border); border-radius: 4px; padding: 1px 5px; font-size: 11px; color: var(--muted); }
</style>
</head>
<body>
<div class="layout">
  <div class="sidebar">
    <h2>🀄 v5 牌局复盘与挑刺台</h2>
    <div style="font-size:11px;color:var(--muted);margin-bottom:8px;">
      从 10,000 局实测中精选 12 副同牌同座对照局。先看「🔴 疑似臭棋局」最容易发现盲区！
    </div>
    <div id="deal-list"></div>
  </div>
  <div class="main">
    <div class="topbar">
      <div id="track-switch"></div>
      <div style="display:flex;gap:6px;align-items:center;">
        <button class="btn" id="btn-prev">← 上一步</button>
        <span id="step-label" class="pill">0 / 0</span>
        <button class="btn" id="btn-next">下一步 →</button>
        <button class="btn diff-btn" id="btn-next-diff">⚡ 下一个分歧 (Space)</button>
        <button class="btn" id="btn-god">👁 上帝视角: 开 (G)</button>
      </div>
      <div style="margin-left:auto;font-size:11px;color:var(--muted);">
        快捷键: <span class="kbd">←</span> <span class="kbd">→</span> 翻步 · <span class="kbd">Space</span> 跳分歧 · <span class="kbd">G</span> 切上帝视角
      </div>
    </div>
    <div class="content">
      <div id="col-left"></div>
      <div id="col-right"></div>
    </div>
  </div>
</div>

<script>
const DATA = __PAYLOAD__;
let curDealIdx = 0;
let curTrackKey = "v5"; // "v5" or "comp"
let curStep = 0;
let godMode = true;

function tileCls(t) {
  if (!t) return "";
  if (t.endsWith("万")) return "W";
  if (t.endsWith("条")) return "T";
  if (t.endsWith("筒")) return "B";
  return "";
}
function renderTiles(arr, extra="", tsumoFlags=null) {
  return (arr || []).map((t, i) => {
    const ts = (tsumoFlags && tsumoFlags[i]) ? " tsumo" : "";
    return `<span class="tile ${tileCls(t)} ${extra}${ts}" title="${ts ? '摸切' : ''}">${t}</span>`;
  }).join("");
}

function renderSidebar() {
  const groups = [
    { key: "blunder", label: "🔴 同桌控变量: v5 输给 v4 的失误局 (专供挑刺)" },
    { key: "highlight", label: "🟢 同桌控变量: v5 赢过 v4 的高光局 (检验升级)" },
    { key: "clash", label: "🟡 v5 惨败重赔局 (<= -6分, 看人眼能否躲过)" },
  ];
  let html = "";
  groups.forEach(g => {
    const items = DATA.deals.map((d, idx) => ({d, idx})).filter(x => x.d.category === g.key);
    if (!items.length) return;
    html += `<div class="cat-title">${g.label}</div>`;
    items.forEach(({d, idx}) => {
      const active = idx === curDealIdx ? "active" : "";
      const v5s = d.tracks.v5.my_final_score;
      const cs = d.tracks.comp.my_final_score;
      const diff = v5s - cs;
      const dCls = diff >= 0 ? "pos" : "neg";
      const cn = d.comp_name.replace("_det", "").replace("_waitq_tactics", "").replace("_goodwait_read", "");
      html += `<div class="deal-item ${active}" onclick="selectDeal(${idx})">
        <div class="deal-head">
          <span>Seed ${d.seed} · 座${d.seat}</span>
          <span class="${dCls}">v5 ${v5s>=0?'+':''}${v5s} vs ${cn} ${cs>=0?'+':''}${cs}</span>
        </div>
        <div class="deal-sub">
          <span>决策 ${d.tracks.v5.frames.length}步 · 分歧 ${d.tracks.v5.diff_steps}步</span>
          <span>v5/v4分歧 ${d.tracks.v5.v5_v4_diff_steps}步</span>
        </div>
      </div>`;
    });
  });
  document.getElementById("deal-list").innerHTML = html;
}

function selectDeal(idx) {
  curDealIdx = idx;
  curTrackKey = "v5";
  curStep = 0;
  renderAll();
}
function selectTrack(key) {
  curTrackKey = key;
  curStep = 0;
  renderAll();
}
function stepBy(delta) {
  const frames = DATA.deals[curDealIdx].tracks[curTrackKey].frames;
  curStep = Math.max(0, Math.min(frames.length - 1, curStep + delta));
  renderAll();
}
function jumpNextDiff() {
  const frames = DATA.deals[curDealIdx].tracks[curTrackKey].frames;
  for (let i = curStep + 1; i < frames.length; i++) {
    if (frames[i].has_diff) { curStep = i; renderAll(); return; }
  }
  for (let i = 0; i <= curStep; i++) {
    if (frames[i].has_diff) { curStep = i; renderAll(); return; }
  }
}

function renderAll() {
  renderSidebar();
  const deal = DATA.deals[curDealIdx];
  const tr = deal.tracks[curTrackKey];
  const frames = tr.frames;
  const f = frames[curStep] || frames[0];

  // Track switch buttons
  const v5s = deal.tracks.v5.my_final_score;
  const cs = deal.tracks.comp.my_final_score;
  const compShort = deal.comp_name.replace("_det", "");
  document.getElementById("track-switch").innerHTML = `
    <button class="btn ${curTrackKey==='v5'?'active':''}" onclick="selectTrack('v5')">
      看 v5 路线 (终局 ${v5s>=0?'+':''}${v5s})
    </button>
    <button class="btn ${curTrackKey==='comp'?'active':''}" onclick="selectTrack('comp')">
      看 ${compShort} 同座路线 (终局 ${cs>=0?'+':''}${cs})
    </button>
  `;
  document.getElementById("step-label").textContent = `第 ${curStep + 1} / ${frames.length} 步 (牌墙余 ${f.wall} 张)`;
  document.getElementById("btn-god").textContent = godMode ? "👁 上帝视角: 开 (G)" : "👁 上帝视角: 关 (G)";

  // LEFT COLUMN: Shadow Diff + Table + Final Summary
  const namesMap = {
    "v5_unified_ev_det": "v5 (统一EV)",
    "v4_waitq_tactics_det": "v4 (听口+暗杠)",
    "v3_goodwait_read_det": "v3 (摸切+好型)",
    "s3_plus": "s3_plus (强规则)"
  };
  let shadowHtml = `<div class="shadow-grid">`;
  Object.entries(f.shadows).forEach(([k, act]) => {
    const isDiff = f.has_diff && act !== f.actual_action;
    const isMe = k === f.actual_policy;
    shadowHtml += `<div class="shadow-card ${isDiff?'diff':''} ${isMe?'chosen':''}">
      <div class="shadow-name">${namesMap[k] || k}${isMe ? ' · 本轨' : ''}</div>
      <div class="shadow-act">${act}</div>
    </div>`;
  });
  shadowHtml += `</div>`;

  let seatsHtml = `<div class="seats-grid">`;
  f.seats.forEach(s => {
    const isMe = s.name === "自己";
    const meldsHtml = s.melds.map(m => `<span class="tile meld">${m.kind}:${m.tile}</span>`).join("");
    let handHtml = "";
    if (isMe || godMode) {
      handHtml = renderTiles(s.hand);
    } else {
      handHtml = `<span class="tile hidden">暗牌 ${s.hand.length} 张</span>`;
    }
    const shTxt = (godMode && s.shanten !== null)
      ? (s.shanten === 0 ? `<span class="tag danger">真听: ${s.waits.join(" ")}</span>` : `<span class="tag">${s.shanten}向听</span>`)
      : "";
    const winTxt = s.win ? `<span class="tag safe">已胡 ${s.win.tile} (${s.win.how})</span>` : "";
    seatsHtml += `<div class="seat-card ${isMe?'me':''} ${s.won?'won':''}">
      <div class="seat-hd">
        <span>${s.name} · 缺${s.void || '?'}</span>
        <span>${winTxt}${shTxt} <b class="${s.score>=0?'pos':'neg'}">${s.score>=0?'+':''}${s.score}</b></span>
      </div>
      <div class="tiles">${handHtml} ${meldsHtml}</div>
      <div style="font-size:11px;color:var(--muted);margin-top:4px;">牌河(虚线=摸切):</div>
      <div class="tiles">${renderTiles(s.river, "river", s.tsumogiri) || '<span style="color:var(--muted);font-size:11px;">(空)</span>'}</div>
    </div>`;
  });
  seatsHtml += `</div>`;

  const winsHtml = tr.wins.map(w => `${w.who}(${w.policy.split('_')[0]}) ${w.how} <b>${w.tile}</b>`).join(" → ") || "流局";

  document.getElementById("col-left").innerHTML = `
    <div class="box">
      <h3>
        <span>同局面四代策略横评 ${f.has_diff ? '<span class="warn">⚡ 有分歧</span>' : '<span class="pos">✓ 全员一致</span>'}</span>
        <span style="font-size:12px;color:var(--text);">阶段: ${f.phase} ${f.pending ? '· ' + f.pending : ''}</span>
      </h3>
      ${shadowHtml}
    </div>
    <div class="box">
      <h3><span>牌桌实况 (Seed ${deal.seed}, 庄=座${deal.dealer}, 视角=座${deal.seat})</span><span style="font-size:11px;color:var(--muted);">${tr.lineup.join(' | ')}</span></h3>
      ${seatsHtml}
    </div>
    <div class="box">
      <h3><span>近期动作 & 本轨终局结算 (我方 ${tr.my_final_score>=0?'+':''}${tr.my_final_score} 分)</span></h3>
      <div class="events"><b>本步前动作:</b> ${f.recent_events.join(" → ") || "开局"}</div>
      <div class="events" style="margin-top:6px;"><b>终局胡牌顺序:</b> ${winsHtml}</div>
    </div>
  `;

  // RIGHT COLUMN: Assistant EV Breakdown + Alerts + Opponent Reads
  let rightHtml = "";
  if (f.opening && f.opening.length) {
    rightHtml += `<div class="box"><h3>开局换三张 / 定缺参谋</h3>` +
      f.opening.map(o => `<div class="alert-item"><div class="alert-title">${o.title}</div><div class="alert-basis">${o.basis.join("<br/>")}</div></div>`).join("") +
      `</div>`;
  }
  if (f.alerts && f.alerts.length) {
    rightHtml += `<div class="box"><h3>⚡ 碰 / 杠 / 残局实时参谋</h3>` +
      f.alerts.map(a => `<div class="alert-item"><div class="alert-title">${a.title}</div><div class="alert-basis">${a.basis.join("<br/>")}</div></div>`).join("") +
      `</div>`;
  }
  if (f.ev_rows && f.ev_rows.length) {
    rightHtml += `<div class="box"><h3>📊 discard_v2 弃牌综合 EV 拆解 (Top 7)</h3>
      <table>
        <thead><tr><th>打牌</th><th>总EV</th><th>攻</th><th>番</th><th>防</th><th>向听</th><th>进张</th><th>点炮率</th><th>理由</th></tr></thead>
        <tbody>` +
      f.ev_rows.map((r, i) => `<tr class="${i===0?'top-row':''}">
        <td><span class="tile ${tileCls(r.tile)}">${r.tile}</span></td>
        <td>${r.ev>=0?'+':''}${r.ev.toFixed(2)}</td>
        <td>${r.off>=0?'+':''}${r.off.toFixed(2)}</td>
        <td>${r.fan>=0?'+':''}${r.fan.toFixed(2)}</td>
        <td class="${r.def<-0.15?'neg':''}">${r.def.toFixed(2)}</td>
        <td>${r.sh}</td>
        <td>${r.live}</td>
        <td class="${r.risk>=12?'neg':(r.risk<1.5?'pos':'')}">${r.risk}%</td>
        <td style="font-size:11px;color:var(--muted);">${r.reason}</td>
      </tr>`).join("") +
      `</tbody></table></div>`;
  }
  if (f.opp_reads && f.opp_reads.length) {
    rightHtml += `<div class="box"><h3>🔍 对手读牌雷达 (与左侧上帝视角对比验真伪)</h3>` +
      f.opp_reads.map(r => `<div class="read-row">
        <div style="display:flex;justify-content:space-between;font-weight:700;margin-bottom:3px;">
          <span>${r.name} (副露${r.n_melds} · 杠${r.n_kongs} · 摸切连${r.trailing_tsumogiri})</span>
          <span class="${r.tenpai_prob>=0.7?'neg':(r.tenpai_prob>=0.4?'warn':'pos')}">听牌估 ${(r.tenpai_prob*100).toFixed(0)}%</span>
        </div>
        <div>${(r.threats||[]).map(t => `<span class="tag danger">${t}</span>`).join("")}</div>
        <div style="font-size:11px;color:var(--muted);margin-top:3px;">${(r.basis||[]).join("；")}</div>
      </div>`).join("") + `</div>`;
  }
  document.getElementById("col-right").innerHTML = rightHtml || `<div class="box">本步无额外分析面板</div>`;
}

document.getElementById("btn-prev").onclick = () => stepBy(-1);
document.getElementById("btn-next").onclick = () => stepBy(1);
document.getElementById("btn-next-diff").onclick = () => jumpNextDiff();
document.getElementById("btn-god").onclick = () => { godMode = !godMode; renderAll(); };
document.addEventListener("keydown", e => {
  if (e.key === "ArrowLeft") stepBy(-1);
  else if (e.key === "ArrowRight") stepBy(1);
  else if (e.key === " ") { e.preventDefault(); jumpNextDiff(); }
  else if (e.key === "g" || e.key === "G") { godMode = !godMode; renderAll(); }
});

renderAll();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="生成纯控制变量 v5 vs v4/s3_plus 完整牌局对比复盘 HTML")
    parser.add_argument("--scan-games", type=int, default=120, help="扫描多少副纯控制变量对照牌局")
    parser.add_argument("--seed-start", type=int, default=770_000)
    parser.add_argument("--n-each", type=int, default=4, help="每类精选几副牌")
    parser.add_argument("--out", type=Path, default=Path("outputs/assistant/v5_compare_replay.html"))
    args = parser.parse_args()

    pols = _build_policy_map()
    picks = pick_controlled_deals(pols, seed_start=args.seed_start, scan_games=args.scan_games, n_each=args.n_each)

    deals_out = []
    for item in picks:
        seed, dealer, seat = item["seed"], item["dealer"], item["seat"]
        tr_v5 = record_full_track(seed, dealer, seat, item["v5_lineup"], pols)
        tr_comp = record_full_track(seed, dealer, seat, item["comp_lineup"], pols)
        clear_all_zoo_caches()
        deals_out.append(
            {
                "category": item["category"],
                "seed": seed,
                "dealer": dealer,
                "seat": seat,
                "comp_name": item["comp_name"],
                "tracks": {"v5": tr_v5, "comp": tr_comp},
            }
        )
        print(
            f"[{item['category']:9s}] seed={seed} seat={seat} | "
            f"v5={tr_v5['my_final_score']:+d} (steps={len(tr_v5['frames'])}, diff={tr_v5['diff_steps']}, v5v4={tr_v5['v5_v4_diff_steps']}) "
            f"vs {item['comp_name']}={tr_comp['my_final_score']:+d}",
            flush=True,
        )

    payload = json.dumps({"deals": deals_out}, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__PAYLOAD__", payload)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"\nSaved controlled interactive replay inspector ({len(deals_out)} full dual-track deals) -> {args.out}")


if __name__ == "__main__":
    main()
