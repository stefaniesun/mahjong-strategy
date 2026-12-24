from __future__ import annotations

from dataclasses import replace

import pytest

from decision_core import build_decision_snapshot, simulate_big_hand_assist
from decision_core.big_hand_assist import _recommend_actions
from engine.game import Game
from engine.hand import Hand
from engine.tiles import Suit


def test_big_hand_assist_exposes_route_components_and_action_ids() -> None:
    game = Game(seed=149)
    state = game.reset()
    state.phase = "play"
    state.void_suits = [Suit.WAN, Suit.TIAO, Suit.BING, Suit.WAN]
    state.current_player = 0
    snapshot = build_decision_snapshot(
        state,
        0,
        legal_actions=game.legal_actions(0),
    )
    result = snapshot.derived["big_hand_assist"]

    assert result.routes
    assert result.recommended_mode in {"pursue_big_hand", "switch_fast_win", "balanced", "defense", "unknown"}
    assert all(route.probability >= 0.0 for route in result.routes)
    assert all(action_id >= 0 for action_id in result.recommended_action_ids)
    assert simulate_big_hand_assist(snapshot).to_dict() == result.to_dict()


def _dealer_opening():
    # Actual first discard reviewed in the UI, after exchanging 8W 8W 9W.
    game = Game(seed=1514526301)
    state = game.reset()
    state.phase = "play"
    state.void_suits = [Suit.WAN, Suit.BING, Suit.BING, Suit.WAN]
    state.hands[0] = Hand.from_strings("4W 1T 3T 4T 5T 6T 7T 1B 2B 4B 5B 6B 7B 9B".split())
    return build_decision_snapshot(state, 0, legal_actions=game.legal_actions(0))


def test_first_discard_clears_void_without_removing_other_legal_choices():
    snapshot = _dealer_opening()
    table = snapshot.candidates["table"]
    rows = {row.action["tile"]: row for row in table.candidates}
    assert len(rows) == 14
    assert rows["4W"].hand_shape.post_shanten == rows["2B"].hand_shape.post_shanten == 2
    assert rows["4W"].hand_shape.useful_live_count == 49
    assert rows["2B"].hand_shape.useful_live_count == 27
    assert rows["4W"].defense.multi_ron_probability > rows["2B"].defense.multi_ron_probability
    result = snapshot.derived["big_hand_assist"]
    assert result.recommended_route == "ordinary_fast_win"
    assert result.recommended_action_ids == (rows["4W"].action_id,)
    assert "clear_void_first" in result.reasons
    assert "fast_win_draw_risk" in result.reasons


@pytest.mark.parametrize("route", ["pure_suit_B", "seven_pairs", "all_triplets", "defense_fallback"])
def test_clear_void_policy_is_independent_of_the_planned_route(route):
    snapshot = _dealer_opening()
    table = snapshot.candidates["table"]
    own = snapshot.derived["own_hand_structure"]
    ids = _recommend_actions(table, route, own)
    assert [table.by_action_id(i).action["tile"] for i in ids] == ["4W"]


def test_draw_probability_is_the_share_of_expected_wall_copies():
    snapshot = _dealer_opening()
    locations = snapshot.beliefs["tile_location"]
    mass = {r.tile: r.unresolved_count * r.probabilities["wall"] for r in locations}
    for row in snapshot.candidates["table"].candidates:
        useful = row.extensions["useful_tiles"]
        expected = sum(mass[t] for t in useful) / sum(mass.values())
        assert row.future.wall_draw_probability == pytest.approx(expected)


def test_fast_win_compares_draws_and_risk_even_after_void_is_cleared():
    snapshot = _dealer_opening()
    table = snapshot.candidates["table"]
    rows = {row.action["tile"]: row for row in table.candidates}
    own = replace(snapshot.derived["own_hand_structure"], void_tile_count=0)
    # Two equal-shanten candidates with disjoint draw and risk preferences.
    wide, narrow = rows["1T"], rows["2B"]
    options = replace(table, candidates=(wide, narrow))
    assert _recommend_actions(options, "ordinary_fast_win", own)[0] == wide.action_id
    assert _recommend_actions(options, "defense_fallback", own)[0] == narrow.action_id
    unsafe = replace(wide, defense=replace(wide.defense, multi_ron_probability=0.6))
    options = replace(table, candidates=(unsafe, narrow))
    assert _recommend_actions(options, "ordinary_fast_win", own)[0] == narrow.action_id
