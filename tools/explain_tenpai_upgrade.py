"""打印 0 向听候选的“换听改良张”明细: 摸哪张、打哪张、能把听口从几张拓到几张。"""
import json
import sys
from pathlib import Path

from assistant.adapters.from_engine import build_state
from assistant.analyzer import analyze
from assistant.counting import compute_counts
from assistant.tiles import tidx as _tidx, from_label, label
from assistant.own_hand import fast_shanten_hand, fast_useful_indices
from play.session import GameSession, HUMAN

SUIT_CN = "万条筒"
SUITS = "W T B".split()


def tname(i):
    return f"{i % 9 + 1}{SUIT_CN[i // 9]}"


class _StubAI:
    pass


payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sess = GameSession(_StubAI(), ai_name="stub", log_dir=Path("outputs/_play_dbg_log"))
sess.restore(payload)
ast = build_state(sess.game.state, sess.recorder, HUMAN)
rep = analyze(ast)
info = rep.own_info

unseen = list(compute_counts(ast).unseen)
counts = compute_counts(ast)
base = [0] * 27
for t in ast.own_hand:
    base[_tidx(t)] += 1
void_idx = SUITS.index(ast.me.void_suit) if ast.me.void_suit else None
fixed = len(ast.me.melds)

print(f"=== 第 {payload.get('hand_no')} 局 墙 {ast.wall_count} 缺门={ast.me.void_suit} ===")
for c in info["candidates"]:
    if c["shanten_after"] != 0:
        continue
    counts13 = list(base)
    counts13[_tidx(from_label(c["tile"]))] -= 1
    waits = {_tidx(from_label(w["tile"])) for w in (c["waits"] or ())}
    wait_live = c["live"]
    print(f"\n### 打 {c['tile']}: 听 {[tname(w) for w in waits]} 共 {wait_live} 张 (ev {c['ev_score']})")
    present = [i for i in range(27) if counts13[i] > 0]
    cand_u = set()
    for p in present:
        s_base = (p // 9) * 9
        for dr in (-2, -1, 0, 1, 2):
            nr = (p - s_base) + dr
            if 0 <= nr < 9:
                u = s_base + nr
                if unseen[u] > 0 and u not in waits:
                    cand_u.add(u)
    rows = []
    for u in sorted(cand_u):
        if void_idx is not None and u // 9 == void_idx:
            continue
        counts13[u] += 1
        best_gain = 0
        best_d = None
        best_ws = []
        for d in present:
            if d == u:
                continue
            counts13[d] -= 1
            if fast_shanten_hand(counts13, fixed, void_idx) == 0:
                ws = fast_useful_indices(counts13, fixed, void_idx, 0)
                gain = sum(unseen[w] for w in ws) - wait_live
                if gain > best_gain:
                    best_gain = gain
                    best_d = d
                    best_ws = [tname(w) for w in ws]
            counts13[d] += 1
        counts13[u] -= 1
        if best_gain > 0:
            rows.append((best_gain, tname(u), unseen[u], tname(best_d) if best_d is not None else "-", best_ws))
    rows.sort(reverse=True)
    total = sum(cu * (1.0 if g >= 2 else 0.55) for g, u, cu, d, ws in rows)
    for g, u, cu, d, ws in rows[:10]:
        print(f"   摸 {u}(余{cu}) 打 {d} -> 听 {'/'.join(ws)}  gain={g}{'  [满权]' if g >= 2 else '  [半权0.55]'}")
    print(f"   合计改良权重 = {total:.2f}  (公式: log1p(该值) × w_tenpai_upgrade × 墙系数)")
