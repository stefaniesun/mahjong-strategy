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


def test_pong_into_pure_flush_tenpai_is_not_suppressed_by_1sh_flush_potential():
    """复现第 4 局第 51 步: 7W + 12 张筒(22 333 44 567 88B), 两家缺筒, 下家打 8B。
    碰 8B 打 7W 直接 0 向听清一色(听 2/3/4B 共 5 张活口, 含 3B 3 番带根),
    不得因 1 向听不碰侧重复叠加清一色潜力红利(+2.68)而被误判为建议不碰。"""
    own = "7W 2B 2B 3B 3B 3B 4B 4B 5B 6B 7B 8B 8B".split()
    st = make_state(
        own,
        voids={0: "T", 1: "B", 2: "B", 3: "W"},
        rivers={1: ["4T", "1B", "8B"], 2: ["1B", "4W"], 3: ["4W", "9W", "9T"]},
    )
    tile = parse_tile("8B")
    counts = compute_counts(st)
    adv = advise_pong(
        st,
        hand=_hand(own),
        tile=tile,
        discarder=1,
        eff_unseen=tuple(counts.unseen),
        risk_by_idx={},
        counts=counts,
    )
    assert adv["sh_no"] == 1 and adv["sh_yes"] == 0
    assert adv["best_discard"] == "7万"
    assert adv["live_yes"] >= 5
    assert adv["verdict"] == "建议碰", adv["summary"]
    assert adv["delta_ev"] > 1.0


def _hand(tiles):
    from engine.hand import Hand

    h = Hand()
    for t in tiles:
        h.add(parse_tile(t))
    return h
