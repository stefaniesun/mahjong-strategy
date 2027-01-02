"""Unit tests for Gen2 Dual-Core Neural Advisor integration in `decision_review`."""
from __future__ import annotations

import json
from pathlib import Path

from decision_review.session import DecisionReviewSession
from policies.rule_policy import RulePolicy


def _assert_public(data: dict) -> None:
    text = json.dumps(data, ensure_ascii=False)
    for field in ("ground_truth", "replay", "seed", "report", "saved_to"):
        assert f'"{field}"' not in text
    for seat in data.get("view", data.get("public_view"))["seats"][1:]:
        assert "hand" not in seat
    public = data["decision_snapshot"]["public"]
    for player in public["players"][1:]:
        assert player["concealed_hand"]["status"] == "unknown"


def test_gen2_neural_advisor_public_only_and_conservation_guards(tmp_path: Path) -> None:
    session = DecisionReviewSession(RulePolicy(), ai_name="rule", log_dir=tmp_path, rng_seed=1)
    data = session.view()
    _assert_public(data)

    nn_open = data["review_context"]["neural_advisor"]
    assert nn_open["available"] is True
    legal_ids = {c["action_id"] for c in data["review_context"]["candidate_table"]["candidates"]}
    assert nn_open["recommended_action_id"] in legal_ids
    assert isinstance(nn_open["value_pts"], float)
    assert nn_open["top_actions"]
    assert nn_open["dealin_prob"] is None

    # Step through swap_three -> declare_void -> play
    session.act(data["view"]["position_id"], data["review_context"]["recommended_action_ids"][0])
    data2 = session.view()
    _assert_public(data2)
    assert data2["view"]["phase"] == "declare_void"
    assert data2["review_context"]["neural_advisor"]["recommended_action_id"] in {
        c["action_id"] for c in data2["review_context"]["candidate_table"]["candidates"]
    }

    session.act(data2["view"]["position_id"], data2["review_context"]["recommended_action_ids"][0])
    play = session.view()
    _assert_public(play)
    assert play["view"]["phase"] == "play"

    nn_play = play["review_context"]["neural_advisor"]
    assert nn_play["available"] is True
    assert nn_play["gen_tag"] in ("Gen3", "Gen4")
    assert nn_play["unified_beliefs"] is True
    assert len(nn_play["dealin_prob"]) == 27
    assert len(nn_play["tile_location"]) == 27
    assert set(nn_play["opp_tenpai"].keys()) == {"1", "2", "3"}
    assert set(nn_play["opp_pure_suit"].keys()) == {"1", "2", "3"}
    if nn_play["gen_tag"] == "Gen4":
        assert len(nn_play["pong_trap_prob"]) == 27
        assert len(nn_play["big_dealin_prob"]) == 27
        for ti in range(27):
            assert 0.0 <= nn_play["big_dealin_prob"][ti] <= nn_play["dealin_prob"][ti] + 1e-6
            unres = play["review_context"]["tile_location"][ti]["unresolved_count"]
            if unres < 2:
                assert nn_play["pong_trap_prob"][ti] == 0.0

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

    # Step 15 turns into mid/late game and verify empty-wall guard
    for _ in range(15):
        cur = session.view()
        _assert_public(cur)
        if cur["view"]["finished"]:
            break
        rec_ids = cur["review_context"]["recommended_action_ids"]
        cands = cur["review_context"]["candidate_table"]["candidates"]
        pick_id = rec_ids[0] if rec_ids else cands[0]["action_id"]
        session.act(cur["view"]["position_id"], pick_id)

    if not session.state.finished and session.state.phase == "play":
        # Simulate haidi (wall == 0) conservation guard directly
        saved_wall = list(session.state.wall)
        try:
            session.state.wall.clear()
            session.positions.clear()
            haidi = session.view()
            _assert_public(haidi)
            for loc in haidi["review_context"]["neural_advisor"]["tile_location"]:
                assert loc["wall"] == 0.0
        finally:
            session.state.wall[:] = saved_wall
