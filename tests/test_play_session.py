"""人机对局会话:能连续打完多局、牌局可原样复现、发给前端的视图不泄露别人的暗牌。"""
import json
import random

from engine.actions import ActionKind
from play.ai import load_ai
from play.session import GameSession, replay_hand
from policies.rule_policy import RulePolicy


def test_immediate_added_kong_label_and_income_survive_replacement_draw(tmp_path):
    from assistant.adapters.from_engine import build_state
    from assistant.alerts import _kong_income
    from assistant.tactics import advise_kong
    from engine.hand import Hand
    from engine.meld import Meld, MeldKind
    from engine.tiles import parse_tile

    session = GameSession(RulePolicy(), ai_name="rule", log_dir=tmp_path, rng_seed=11)
    state = session.state
    state.phase = "play"
    state.current_player = 0
    tile = parse_tile("5W")
    state.hands[0] = Hand.from_strings("5W 1T 2T 3T 4T 5T 6T 7T 8T 9T 1B".split())
    state.hands[0].melds.append(Meld(MeldKind.PONG, (tile,) * 3, exposed=True, from_player=1))
    state.wall = [parse_tile("8B"), parse_tile("9B")]
    state.last_drawn[0] = tile
    button = next(b for b in session.view(include_report=False)["decision"]["buttons"] if b["kind"] == "kong")
    assert button["label"].startswith("明杠")
    view = build_state(state, session.recorder, 0)
    advice = advise_kong(view, state.hands[0], tile, "added", 1, 1, {})
    assert "3 分" in advice["reasons"][0]
    session._step(0, session.human_legal()[button["index"]])
    assert "明杠" in session.events[-1]["text"]
    assert _kong_income(build_state(state, session.recorder, 0)) == 3


def _human_move(session: GameSession, rng: random.Random) -> None:
    decision = session.view(include_report=False)["decision"]
    if decision["swap"]:
        action = rng.choice([a for a in session.human_legal() if a.kind is ActionKind.SWAP_THREE])
        session.act({"kind": "swap_three", "tiles": [f"{t.rank}{t.suit.value}" for t in action.tiles]})
    elif decision["void"]:
        session.act({"kind": "declare_void", "suit": rng.choice(decision["void"])})
    elif decision["buttons"] and rng.random() < 0.5:
        session.act({"index": rng.choice(decision["buttons"])["index"]})
    elif decision["discard"]:
        session.act({"kind": "discard", "tile": rng.choice(decision["discard"])})
    else:
        session.act({"index": decision["buttons"][-1]["index"]})


def test_session_plays_consecutive_hands_and_logs_replayable_records(tmp_path):
    ai, name = load_ai("rule")
    session = GameSession(ai, ai_name=name, log_dir=tmp_path, rng_seed=11)
    rng = random.Random(5)
    for _ in range(3):
        while not session.state.finished:
            session.advance()
            if session.waiting_for_human():
                _human_move(session, rng)
        view = session.view()
        assert sum(seat["score"] for seat in view["seats"]) == 0
        game, _ = replay_hand(session.seed, session.log.dealer, session.log.steps)
        assert game.state.to_dict() == session.state.to_dict()
        session.new_hand()
    assert session.hand_no == 4
    assert len(list(tmp_path.glob("hand*_seed*.json"))) == 3
    assert sum(session.totals) == 0


def test_view_never_contains_other_players_hidden_tiles_before_the_hand_ends(tmp_path):
    session = GameSession(RulePolicy(), ai_name="rule", log_dir=tmp_path, rng_seed=3)
    rng = random.Random(1)
    checked = 0
    while not session.state.finished:
        session.advance()
        view = session.view()
        if not view["finished"]:
            for seat in view["seats"][1:]:
                assert seat["hand"] is None
            # 行牌中(含有人先胡牌后)不得提前暴露本局得分或实时累积分, 防止通过赢分反推番型/手牌
            for idx, seat in enumerate(view["seats"]):
                assert seat["score"] == 0
                assert seat["total"] == session.totals[idx]
            checked += 1
        if session.waiting_for_human():
            _human_move(session, rng)
    assert checked > 20
    assert all(seat["hand"] is not None for seat in session.view()["seats"])


def test_mark_saves_note_with_replayable_position(tmp_path):
    session = GameSession(RulePolicy(), ai_name="rule", log_dir=tmp_path, rng_seed=8)
    session.advance()
    session.mark("这里应该提醒换牌")
    entry = json.loads((tmp_path / "marks.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert entry["note"] == "这里应该提醒换牌"
    game, _ = replay_hand(entry["replay"]["seed"], entry["replay"]["dealer"], entry["replay"]["steps"])
    assert game.state.phase == session.state.phase
    assert entry["report"] is not None
