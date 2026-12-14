"""碰牌判定: 单行道(清一色)不守门清七对的硬护栏解除。

复现 2026-12-06 敌方打 5筒 的实战局面:
我缺条, 暗牌 12 张筒 + 1 张 7万 = 5 对子 + 3 单张(清七对 1 向听), 场上/牌墙均健康。
按旧逻辑"带根/清一色 5 对子硬守七对"会判建议不碰, 但碰 5筒 打 7万 后:
  - 向听不变(1 → 1), 进张 9 → 23 张, 听口从 2 门变 2~4 门;
  - 3 番封顶下 清七对(2+2) 与 清一色+对对胡(1+2) 同番, 番数不亏, 速度大赚。
"""
from __future__ import annotations

from assistant.counting import compute_counts
from assistant.tactics import advise_pong
from engine.tiles import parse_tile
from assistant_fixtures import make_state


def test_flush_route_releases_seven_pairs_guard_and_pongs():
    own = "7W 1B 3B 3B 5B 5B 6B 7B 7B 8B 8B 9B 9B".split()
    st = make_state(own, voids={0: "T", 1: "W", 2: "B", 3: "T"})
    assert st.wall_count >= 18
    tile = parse_tile("5B")
    counts = compute_counts(st)
    adv = advise_pong(
        st,
        hand=_hand(own),
        tile=tile,
        discarder=2,
        eff_unseen=tuple(counts.unseen),
        risk_by_idx={},
        counts=counts,
    )
    assert adv["sh_no"] == 1 and adv["sh_yes"] == 1
    assert adv["live_yes"] >= adv["live_no"] + 8
    assert adv["best_discard"] == "7万"
    assert adv["verdict"] == "建议碰", adv["summary"]
    assert "单行道" in adv["summary"], adv["summary"]
    assert "守七对" in " ".join(adv["reasons"])


def _hand(tiles):
    from engine.hand import Hand

    h = Hand()
    for t in tiles:
        h.add(parse_tile(t))
    return h
