from __future__ import annotations

from dataclasses import replace

import pytest

from decision_core import build_decision_snapshot, simulate_big_hand_assist
from decision_core.big_hand_assist import _recommend_actions
from engine.config import RuleConfig
from engine.game import Game
from engine.hand import Hand
from engine.meld import Meld, MeldKind
from engine.tiles import Suit, parse_tile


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


def test_big_hand_route_counts_exposed_tiles_and_uses_score_equivalent_value():
    game = Game(seed=242)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [Suit.TIAO, Suit.BING, Suit.BING, Suit.BING]
    state.hands[0] = Hand.from_strings("2B 6B 7B 8B 8B 9B 1W 2W 5W 7W 8W".split())
    state.hands[0].add_meld(Meld(MeldKind.PONG, (parse_tile("1B"),) * 3, exposed=True, from_player=1))
    state.wall = state.wall[:26]
    snapshot = build_decision_snapshot(state, 0, legal_actions=game.legal_actions(0))

    assist = snapshot.derived["big_hand_assist"]
    route = next(item for item in assist.routes if item.route == "pure_suit_B")
    assert "route_suit_total=9" in route.reasons
    assert route.expected_score > route.completion_probability * route.expected_fan
    assert assist.single_way is True
    assert assist.recommended_route == "pure_suit_B"


def test_single_way_big_hand_route_is_explicitly_marked():
    game = Game(seed=243)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [Suit.TIAO, Suit.BING, Suit.BING, Suit.BING]
    state.hands[0] = Hand.from_strings("1B 2B 3B 4B 5B 6B 7B 8B 8B 9B 1W 2W 5W".split())
    state.wall = state.wall[:40]
    snapshot = build_decision_snapshot(state, 0, legal_actions=game.legal_actions(0))
    assist = snapshot.derived["big_hand_assist"]

    assert assist.single_way is True
    assert assist.recommended_route == "pure_suit_B"
    assert "single_way_big_hand" in assist.reasons
    route = next(item for item in assist.routes if item.route == "pure_suit_B")
    assert route.single_way is True
    table = snapshot.candidates["table"]
    assert all(not table.by_action_id(action_id).action["tile"].endswith("B") for action_id in assist.recommended_action_ids)


def test_expected_route_score_uses_configured_base_score():
    def make_snapshot(base_score: int):
        game = Game(seed=244, config=RuleConfig(base_score=base_score))
        state = game.reset()
        state.phase = "play"
        state.current_player = 0
        state.void_suits = [Suit.TIAO, Suit.BING, Suit.BING, Suit.BING]
        state.hands[0] = Hand.from_strings(
            "1B 2B 3B 4B 5B 6B 7B 8B 8B 9B 1W 2W 5W".split()
        )
        state.wall = state.wall[:40]
        return build_decision_snapshot(state, 0, legal_actions=game.legal_actions(0))

    score_one = next(
        route.expected_score
        for route in make_snapshot(1).derived["big_hand_assist"].routes
        if route.route == "pure_suit_B"
    )
    score_three = next(
        route.expected_score
        for route in make_snapshot(3).derived["big_hand_assist"].routes
        if route.route == "pure_suit_B"
    )
    assert score_three == pytest.approx(score_one * 3.0)


def test_single_way_keeps_widest_same_suit_wait_when_every_discard_is_target_suit():
    game = Game(seed=245)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [Suit.BING, Suit.TIAO, Suit.TIAO, Suit.WAN]
    state.hands[0] = Hand.from_strings("1T 3T 4T 4T".split())
    state.hands[0].add_meld(Meld(MeldKind.KONG, (parse_tile("9T"),) * 4, exposed=True, from_player=1))
    state.hands[0].add_meld(Meld(MeldKind.KONG, (parse_tile("6T"),) * 4, exposed=True, from_player=3))
    state.hands[0].add_meld(Meld(MeldKind.PONG, (parse_tile("5T"),) * 3, exposed=True, from_player=3))
    state.last_drawn[0] = parse_tile("4T")
    state.wall = state.wall[:34]
    snapshot = build_decision_snapshot(state, 0, legal_actions=game.legal_actions(0))
    own = snapshot.derived["own_hand_structure"]
    ids = _recommend_actions(snapshot.candidates["table"], "pure_suit_T", own, preserve_route=True)
    assert snapshot.candidates["table"].by_action_id(ids[0]).action["tile"] == "1T"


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


def test_single_way_rejects_four_way_contested_and_heavily_depleted_suits():
    # 10 BING tiles, but 0 opponents void BING (all 4 seats compete for BING) -> must NOT lock single_way.
    game = Game(seed=246)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [Suit.TIAO, Suit.WAN, Suit.WAN, Suit.TIAO]
    state.hands[0] = Hand.from_strings("1B 2B 3B 4B 5B 6B 7B 8B 8B 9B 1W 2W 5W".split())
    state.wall = state.wall[:40]
    snap_contested = build_decision_snapshot(state, 0, legal_actions=game.legal_actions(0))
    assist_contested = snap_contested.derived["big_hand_assist"]
    assert assist_contested.single_way is False
    route_contested = next(r for r in assist_contested.routes if r.route == "pure_suit_B")

    # Even with 3 opponents voiding BING, heavy opening depletion (16 BING already dumped)
    # must lower completion_probability and refuse to lock single_way.
    state.void_suits = [Suit.TIAO, Suit.BING, Suit.BING, Suit.BING]
    snap_fresh = build_decision_snapshot(state, 0, legal_actions=game.legal_actions(0))
    route_fresh = next(r for r in snap_fresh.derived["big_hand_assist"].routes if r.route == "pure_suit_B")
    assert route_fresh.completion_probability > route_contested.completion_probability

    state.rivers[1] = [parse_tile(t) for t in "1B 2B 3B 4B 5B 6B".split()]
    state.rivers[2] = [parse_tile(t) for t in "7B 8B 9B 1B 2B 3B".split()]
    state.rivers[3] = [parse_tile(t) for t in "4B 5B 6B 7B".split()]
    snap_depleted = build_decision_snapshot(state, 0, legal_actions=game.legal_actions(0))
    assist_depleted = snap_depleted.derived["big_hand_assist"]
    route_depleted = next(r for r in assist_depleted.routes if r.route == "pure_suit_B")
    assert route_depleted.completion_probability < route_fresh.completion_probability
    assert assist_depleted.single_way is False
