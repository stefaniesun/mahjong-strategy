"""调试: 拆开 0 向听候选的 EV 组成(wait_mass / 听口质量 / 换听改良红利)。

用法: PYTHONPATH=. .venv/Scripts/python.exe tools/_debug_ev.py outputs/_restore_dbg.json
"""
import json
import sys
from pathlib import Path

from play.session import GameSession
from assistant import analyzer
from assistant.adapters.from_engine import build_state
from play.session import HUMAN
from assistant import discard_v2 as dv

SUIT_CN = "万条筒"


class _StubAI:
    """占位, 报告计算不依赖 AI。"""


def tname(i):
    return f"{i % 9 + 1}{SUIT_CN[i // 9]}"


_orig_mass = dv.wait_mass


def mass(w, nv=None, na=None):
    v = _orig_mass(w, nv, na)
    print(f"    [mass] {w['tile']:>3} = {v:.3f}  (墙 {w.get('wall_expected')} / 送 {w.get('active_opp_expected')})")
    return v


_orig_q = dv._wait_quality_multiplier


def q_mult(idx, st, floors, skip_void=False):
    v = _orig_q(idx, st, floors, skip_void=skip_void)
    print(f"    [q]    {tname(idx):>3} 质量系数 = {v:.3f}")
    return v


_orig_gw = dv._tenpai_upgrade_bonus


def gw(counts13, melds, void_idx, live, w_set, unseen, wall, config):
    v = _orig_gw(counts13, melds, void_idx, live, w_set, unseen, wall, config)
    hand_w = {tname(i): counts13[i] for i in range(27) if counts13[i]}
    print(f"  [upgrade] 留牌={hand_w} live={live} 听={sorted(tname(i) for i in w_set)} 墙={wall} -> 红利 {v:.3f}")
    return v


dv.wait_mass = mass
dv._wait_quality_multiplier = q_mult
dv._tenpai_upgrade_bonus = gw

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sess = GameSession(_StubAI(), ai_name="stub", log_dir=Path("outputs/_play_dbg_log"))
sess.restore(payload)
ast = build_state(sess.game.state, sess.recorder, HUMAN)
print(f"=== 第 {payload.get('hand_no')} 局 墙 {ast.wall_count} ===")
rep = analyzer.analyze(ast)
for c in rep.own_info["candidates"]:
    if c["shanten_after"] != 0:
        continue
    print(f"\n打 {c['tile']}  听牌 {c['live']} 张  ev={c['ev_score']} (攻 {c['ev_offense']} / 防 {c['ev_defense']})  {c['ev_reason']}")
    # 重新逐张跑一遍, 让 patch 打印这一手的明细
print("\n提示: 上面的 [mass]/[q]/[upgrade] 是最后一次整体评分时的输出, 顺序即候选处理顺序。")
