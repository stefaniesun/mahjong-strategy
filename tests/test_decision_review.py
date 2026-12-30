from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from decision_core import build_from_game
from decision_core.adapters.from_engine import from_engine
from decision_review.server import create_app
from decision_review.session import DecisionReviewSession, _public_events
from engine.game import Game
from engine.hand import Hand
from engine.meld import Meld, MeldKind
from engine.tiles import Suit, parse_tile
from policies.rule_policy import RulePolicy


def make_session(tmp_path: Path) -> DecisionReviewSession:
    return DecisionReviewSession(RulePolicy(), ai_name="rule", log_dir=tmp_path, rng_seed=1)


def pick(data: dict, action_id: int | None = None) -> dict:
    if action_id is None:
        action_id = data["review_context"]["recommended_action_ids"][0]
    return {"position_id": data["view"]["position_id"], "action_id": action_id}


def assert_public(data: dict):
    text = json.dumps(data)
    for field in ("ground_truth", "replay", "seed", "report", "saved_to"):
        assert f'"{field}"' not in text
    for seat in data.get("view", data.get("public_view"))["seats"][1:]:
        assert "hand" not in seat
    public = data["decision_snapshot"]["public"]
    for player in public["players"][1:]:
        assert player["concealed_hand"]["status"] == "unknown"
    assert sum(x["value"] is not None for x in public["swap_choices"]) <= 2


def test_classic_table_steps_one_visible_event_and_rejects_stale_requests(tmp_path):
    session = make_session(tmp_path)
    client = TestClient(create_app(session))
    start = client.get("/api/state").json()
    after = client.post("/api/act", json={**pick(start), "paced": True}).json()
    assert after["view"]["step"] == 1 and after["view"]["automatic"]
    assert after["view"]["events"][-1]["seat"] == 0
    assert after["view"]["swap_direction"] == session.state.swap_direction
    assert after["view"]["dice"] == list(session.state.dice)
    assert not after["review_context"]["recommended_action_ids"]
    for seat in (1, 2, 3):
        request = {"position_id": after["view"]["position_id"]}
        after = client.post("/api/advance", json=request).json()
        assert_public(after)
        event = after["view"]["events"][-1]
        assert event["kind"] == "swap_three" and event["seat"] == seat
        assert event["tile"] is None and "tiles" not in event
        assert after["view"]["step"] == seat + 1
        assert client.post("/api/advance", json=request).status_code == 409
    assert not after["view"]["automatic"]
    assert len(after["view"]["history"]) == 1
    assert after["view"]["phase"] == "declare_void"
    assert sum(len(s["known_tiles"]) for s in after["view"]["seats"]) == 3
    assert client.post("/api/advance", json={"position_id": after["view"]["position_id"]}).json() == after
    assert client.get("/api/state", params={"position_id": start["view"]["position_id"]}).json()["view"]["events"] == []
    assert len(session.decisions.read_text(encoding="utf8").splitlines()) == 1


def test_review_api_preserves_pre_action_feedback_and_hides_truth(tmp_path, monkeypatch):
    session = make_session(tmp_path)
    def forbidden(*args, **kwargs):
        raise AssertionError("legacy analysis must not run")
    monkeypatch.setattr(session.game_session, "report", forbidden)
    monkeypatch.setattr(session.game_session, "_log_decision", forbidden)
    client = TestClient(create_app(session))
    assert client.get("/").status_code == client.get("/static/analysis.js").status_code == 200
    assert client.get("/tiles/Man2.png").status_code == 200
    data = client.get("/api/state").json()
    assert_public(data)
    assert data["view"]["phase"] == "swap_three"
    assert data["decision_snapshot"]["contract_version"] == "decision.v1"
    assert client.post("/api/new_hand").status_code == 409
    assert client.post("/api/act", json=pick(data, -1)).status_code == 409
    assert client.post("/api/review/feedback", json={"status": "wrong"}).status_code == 422
    feedback = {
        "position_id": data["view"]["position_id"], "status": "wrong",
        "tags": ["missing_feature", "bad_probability"], "expected_action": "保留对子", "note": "换牌去向",
    }
    assert client.post("/api/review/feedback", json=feedback).json() == {"ok": True, "count": 1}
    row = client.get("/api/review/export").json()["reviews"][0]
    assert_public(row)
    assert row["actual_action"] is None
    after = client.post("/api/act", json=pick(data)).json()
    assert_public(after)
    assert after["view"]["phase"] == "declare_void"
    assert client.post("/api/act", json=pick(data)).status_code == 409
    assert client.post("/api/advance").json()["view"] == after["view"]
    play = client.post("/api/act", json=pick(after)).json()
    assert play["view"]["phase"] == "play"
    assert play["review_context"]["big_hand_assist"]["recommended_action_ids"]
    assert client.post("/api/review/feedback", json=feedback).json()["count"] == 2
    old = client.get("/api/state", params={"position_id": feedback["position_id"]}).json()
    assert old["decision_snapshot"] == data["decision_snapshot"]
    assert old["view"]["live_id"] == play["view"]["position_id"]
    for entry in client.get("/api/review/export").json()["reviews"]:
        assert_public(entry)
        assert entry["actual_action"]["action_id"] == pick(data)["action_id"]
        assert entry["note"] == "换牌去向"
        assert entry["decision_snapshot"] == data["decision_snapshot"]
    stored = [json.loads(line) for line in session.reviews.read_text(encoding="utf-8").splitlines()]
    assert stored[0]["ground_truth"] == stored[1]["ground_truth"]
    assert stored[0]["ground_truth"]["opponents"][0]["hand"]
    assert stored[1]["replay"]["steps"] == []
    assert not (tmp_path / "game" / "decisions.jsonl").exists()


def test_entire_hand_replay_and_next_hand(tmp_path):
    session = make_session(tmp_path)
    opening = session.view()
    for _ in range(80):
        data = session.view()
        assert_public(data)
        if data["view"]["finished"]:
            break
        ctx = data["review_context"]
        actions = ctx["candidate_table"]["candidates"]
        ids = [item["action_id"] for item in actions]
        assert ids and len(ids) == len(set(ids))
        assert sum(ctx["own_hand_structure"]["suit_counts"]) == len(data["view"]["hand"]) + bool(data["view"]["drawn"])
        special = next((a for a in actions if a["action"]["kind"] in {"win","self_win","rob_kong_win","kong","pong"}), None)
        action_id = special["action_id"] if special else (ctx["recommended_action_ids"] or ids)[0]
        session.act(**pick(data, action_id))
    assert session.state.finished
    assert sum(session.state.scores) == 0
    assert not data["review_context"]["candidate_table"]["candidates"]
    events = data["decision_snapshot"]["public"]["events"]
    assert all(e["sequence"] == index for index, e in enumerate(events))
    for ev in data["review_context"]["opponent_discard_evidence"]:
        expected = session.game_session.recorder.discards[ev["player_id"]]
        assert len(expected) == ev["discard_count"] == ev["mode_observation_count"]
    start_id = opening["view"]["position_id"]
    session.mark({"position_id": start_id, "status": "correct"})
    session.new_hand()
    view = session.view()["view"]
    assert view["hand_no"] == 2 and not view["history"]
    assert session.export_reviews()[0]["position_id"] == start_id
    client = TestClient(create_app(session))
    assert client.get("/api/state", params={"position_id": start_id}).status_code == 404
    assert client.post("/api/review/feedback", json={"position_id": start_id, "status": "wrong"}).status_code == 409


def test_only_personal_swap_transfers_and_public_melds_survive():
    game = Game(seed=20)
    state = game.reset()
    for p in range(4):
        game.step(p, game.legal_actions(p)[0])
    state.hands[2].add_meld(Meld(MeldKind.KONG, (parse_tile("3T"),)*4))
    for p in range(4):
        public = from_engine(state, p).public
        assert {i for i, x in enumerate(public.swap_choices) if x.value} == {p, (p+state.swap_direction)%4}
        meld = public.players[2].melds.value[0]
        assert not meld.exposed and meld.tiles == ("3T",)*4
        assert public.players[2].concealed_hand.status.value == ("observed" if p == 2 else "unknown")
    record = {"type": "kong", "seat": 2, "tile": "3T", "kong_kind": "concealed"}
    assert _public_events([record])[0].tile == "3T"
    assert _public_events([{**record, "seat": 0}])[0].tile == "3T"


def test_late_game_void_tile_is_not_a_wait_or_a_seven_pairs_route():
    game = Game(seed=5)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [Suit.WAN, Suit.TIAO, Suit.BING, Suit.WAN]
    state.hands[0] = Hand.from_strings(["8W", "6B", "7B", "8B", "2T"])
    for code in ["4B","7T","2T"]:
        state.hands[0].add_meld(Meld(MeldKind.PONG, (parse_tile(code),)*3, exposed=True))
    state.hands[1].add_meld(Meld(MeldKind.PONG, (parse_tile("1W"),)*3, exposed=True))
    snapshot = build_from_game(game, 0)
    rows = {c.action.get("tile"): c for c in snapshot.candidates["table"].candidates if c.kind == "discard"}
    assert rows["2T"].hand_shape.post_shanten >= 1
    assert not rows["2T"].hand_shape.keeps_ting
    assert rows["8W"].hand_shape.post_shanten == 0
    assert rows["8W"].extensions["useful_tiles"] == ["2T"]
    assert snapshot.derived["own_hand_type"].seven_pairs == 0
    opponent = snapshot.beliefs["opponent_hand_type"][0]
    assert opponent.seven_pairs == 0 and opponent.pure_suit[2] == 0
    assert all(x == 0 for x in snapshot.beliefs["opponent_wait"][0].tile_probabilities[9:18])


def test_gen2_neural_advisor_public_only_and_conservation_guards(tmp_path):
    session = make_session(tmp_path)
    data = session.view()
    assert_public(data)
    nn_open = data["review_context"]["neural_advisor"]
    assert nn_open["available"] is True
    legal_ids = {c["action_id"] for c in data["review_context"]["candidate_table"]["candidates"]}
    assert nn_open["recommended_action_id"] in legal_ids
    assert isinstance(nn_open["value_pts"], float)
    assert nn_open["top_actions"] and nn_open["dealin_prob"] is None

    # Advance into play phase
    session.act(**pick(data))
    data2 = session.view()
    session.act(**pick(data2))
    play = session.view()
    assert_public(play)
    assert play["view"]["phase"] == "play"
    nn_play = play["review_context"]["neural_advisor"]
    assert nn_play["available"] is True
    assert len(nn_play["dealin_prob"]) == 27
    assert len(nn_play["tile_location"]) == 27
    assert set(nn_play["opp_tenpai"].keys()) == {"1", "2", "3"}
    assert set(nn_play["opp_pure_suit"].keys()) == {"1", "2", "3"}

    suit_codes = ("W", "T", "B")
    for seat in (1, 2, 3):
        vs = play["view"]["seats"][seat]["void"]
        if vs in suit_codes:
            s_idx = suit_codes.index(vs)
            assert nn_play["opp_pure_suit"][str(seat)][s_idx] == 0.0

    for idx, loc in enumerate(nn_play["tile_location"]):
        unres = play["review_context"]["tile_location"][idx]["unresolved_count"]
        tot = loc["wall"] + loc["next"] + loc["across"] + loc["previous"]
        if unres == 0:
            assert tot == 0.0
        else:
            assert abs(tot - 1.0) < 0.01

