from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace

import pytest

from assistant.bot import AssistantPolicy
from assistant.counting import compute_counts
from assistant.recorder import PublicRecorder
from decision_core.build import build_decision_snapshot
from decision_review.session import DecisionReviewSession, _public_events
from decision_strategy import recommend
from decision_strategy.discard import select_discard
from decision_strategy.projection import assistant_view
from engine.game import Game
from engine.gang import GangKind
from engine.hand import Hand
from engine.meld import Meld, MeldKind
from engine.state import PendingDiscard, PendingRobKong
from engine.tiles import Suit, parse_tile
from play.session import action_to_dict, next_actor
from policies.rule_policy import RulePolicy
from state.action_space import action_to_index


def position(codes, pending=None, *, rob=False):
    game = Game(seed=20)
    state = game.reset()
    state.phase = "play"
    state.void_suits = [Suit.WAN, Suit.TIAO, Suit.BING, Suit.WAN]
    state.hands[0] = Hand.from_strings(codes.split())
    state.current_player = 0
    if pending:
        tile = parse_tile(pending)
        if rob:
            state.pending_rob_kong = PendingRobKong(1, tile, [0])
        else:
            state.pending_discard = PendingDiscard(1, tile)
            state.rivers[1] = [tile]
    return game


def snapshot(game):
    # As in the UI, there is one candidate per tile type.
    return build_decision_snapshot(game.state, 0, legal_actions=list(dict.fromkeys(game.legal_actions(0))))


def check_policy(game):
    snap = snapshot(game)
    advice = recommend(snap)
    original = AssistantPolicy(stochastic=False).choose_from_game(
        game.state, PublicRecorder(game), 0, game.legal_actions(0)
    )
    assert advice["legacy_action_id"] == action_to_index(action_to_dict(original))
    assert advice["recommended_action_ids"]
    for action_id in advice["recommended_action_ids"]:
        assert snap.candidates["table"].by_action_id(action_id).legal
    json.dumps(advice, allow_nan=False)
    return advice, snap.candidates["table"].by_action_id(advice["recommended_action_ids"][0])


def test_reviewed_dealer_hand_and_frozen_comparison(tmp_path):
    review = DecisionReviewSession(RulePolicy(), ai_name="rule", log_dir=tmp_path)
    g = review.game_session
    g.restore({"replay": {"seed": 1514526301, "dealer": 0, "steps": []}})
    for action_id, source in [(304, "swap_v2"), (139, "void_v3")]:
        ctx = review.view()["review_context"]
        strategy = ctx["strategy"]
        reference = AssistantPolicy(stochastic=False).choose_from_game(g.state, g.recorder, 0, g.human_legal())
        assert strategy["source"] == source
        assert strategy["legacy_action_id"] == action_to_index(action_to_dict(reference))
        assert strategy["opening_scores"][0]["action_id"] == ctx["recommended_action_ids"][0]
        assert strategy["simple_action_id"] == ctx["opening"][0]["action_id"]
        review.act(review.position_id, action_id)
    pid = review.position_id
    data = review.view()
    ctx = data["review_context"]
    advice = ctx["strategy"]
    assert ctx["recommended_action_ids"] == [parse_tile("4W").index]
    assert advice["legacy_action_id"] == advice["simple_action_id"] == parse_tile("4W").index
    assert advice["source"] == "discard_v2"
    assert advice["discards"][0]["ev_offense"] > 0
    assert len(advice["discards"]) == len(ctx["candidate_table"]["candidates"])
    review.mark({"position_id": pid, "status": "correct"})
    review.act(pid, parse_tile("4W").index)
    assert review.view(pid)["review_context"]["strategy"] == advice
    assert review.export_reviews()[0]["strategy"] == advice
    assert json.loads(review.decisions.read_text(encoding="utf-8").splitlines()[-1])["strategy"] == advice


@pytest.mark.parametrize("codes,tile,expected", [
    ("3B 3B 1T 2T 3T 4T 5T 6T 7T 8T 9B 8B 8B", "3B", "pong"),
    ("1B 1B 2B 2B 3B 3B 4B 4B 5T 5T 6T 6T 9T", "5T", "pass"),
])
def test_pong_or_pass_retains_follow_up_and_scores(codes, tile, expected):
    game = position(codes, tile)
    advice, action = check_policy(game)
    assert action.kind == expected
    assert {"pong_ev", "pass_ev", "best_discard"} <= advice["tactics"][0].keys()
    if expected == "pass":
        assert "七对" in advice["tactics"][0]["summary"]


def test_zero_fan_flush_opportunity_vs_late_win():
    game = position("1B 2B 3B 4B 5B 6B 7B 8B 9B 5B 5B 1T 2T", "3T")
    game.state.pending_winners = [0]
    advice, action = check_policy(game)
    assert action.kind == "pass" and action.extensions["pass_hu_lock"]
    assert advice["tactics"][0]["fan"] == 0
    game.state.wall = game.state.wall[:23]
    assert check_policy(game)[1].kind == "win"


def test_win_context_and_rob_kong():
    codes = "1B 2B 3B 4B 5B 6B 1T 2T 3T 7T 8T 9T 8B"
    for rob in (True, False):
        game = position(codes, "8B", rob=rob)
        game.state.pending_discard_after_kong = True
        game.state.pending_winners = [0]
        advice, action = check_policy(game)
        assert action.kind == ("rob_kong_win" if rob else "win")
        if not rob:
            assert advice["tactics"][0]["fan"] >= 1
    game = position(codes + " 8B")
    game.state.last_drawn[0] = parse_tile("8B")
    assert check_policy(game)[1].kind == "self_win"


@pytest.mark.parametrize("kind", ["concealed", "exposed", "added"])
def test_kong_recommendations(kind):
    rest = "1T 2T 3T 4T 5T 6T 7T 8T 9T 8B"
    count = {"concealed": 4, "exposed": 3, "added": 1}[kind]
    game = position("3B " * count + rest, "3B" if kind == "exposed" else None)
    if kind == "added":
        game.state.hands[0].add_meld(Meld(MeldKind.PONG, (parse_tile("3B"),)*3, exposed=True))
        game.state.last_drawn[0] = parse_tile("3B")
    advice, pick = check_policy(game)
    assert pick.kind == "kong" and pick.action["kong_kind"] == kind
    assert advice["tactics"][0]["kind"] == kind
    assert advice["recommended_action_ids"] == [pick.action_id]
    if kind == "added":
        assert pick.extensions["kong_income"]["min"] == 3 * game.config.added_kong_payment(True)
        game.state.last_drawn[0] = parse_tile("8B")
        later = snapshot(game).candidates["table"].by_action_id(pick.action_id)
        assert later.extensions["kong_income"]["max"] == 3 * game.config.added_kong_payment(False)


def test_only_own_private_input_affects_strategy():
    game = position("1B 2B 3B 4B 5B 6B 1T 2T 3T 7T 8T 9T 8B 7B")
    state = game.state
    state.last_drawn[0] = parse_tile("7B")
    state.passed_hu_lock[0] = True
    state.passed_fan[0] = 2
    state.hands[1].add_meld(Meld(MeldKind.KONG, (parse_tile("1W"),)*4))
    original = snapshot(game)
    view = assistant_view(original.public)
    assert view.own_last_drawn == "7B" and view.passed_hu_lock and view.passed_fan == 2
    assert view.players[1].melds[0].tile == "1W" and not view.players[1].cannot_win_since_tedashi
    state.last_drawn[1] = parse_tile("6W")
    state.passed_hu_lock[1] = True
    state.wall.reverse()
    state.hands[1].counts = deepcopy(state.hands[2].counts)
    assert recommend(original) == recommend(snapshot(game))


def test_opponent_concealed_kong_is_public_and_counted_once_in_both_models():
    game = position("1B 2B 3B 4B 5B 6B 1T 2T 3T 7T 8T 9T 8B 7B")
    tile = parse_tile("1W")
    game.state.hands[1].add_meld(Meld(MeldKind.KONG, (tile,)*4))
    events = _public_events([dict(type="kong", kong_kind="concealed", tile="1W", seat=1)], {(1, "1W"): 6})
    snap = build_decision_snapshot(game.state, 0, legal_actions=game.legal_actions(0), public_events=events)
    assert events[0].tile == "1W" and events[0].kong_kind == "concealed"
    assert snap.public.players[1].concealed_hand.value is None
    loc = snap.beliefs["tile_location"][tile.index]
    assert (loc.visible_count, loc.unresolved_count) == (4, 0)
    assert all(p == 0 for p in loc.probabilities.values())
    assert all(w.tile_probabilities[tile.index] == 0 for w in snap.beliefs["opponent_wait"])
    assert snap.derived["suit_pressure"].get("W").visible_count == 4
    assert snap.beliefs["opponent_hand_type"][0].pure_suit[2] == 0
    view = assistant_view(snap.public)
    assert view.players[1].melds[0].concealed and view.players[1].melds[0].income == 6
    assert compute_counts(view).seen[tile.index] == 4


def test_real_opponent_kong_survives_review_and_export(tmp_path):
    review = DecisionReviewSession(RulePolicy(), ai_name="rule", log_dir=tmp_path)
    session = review.game_session
    session.restore({"replay": {"seed": 4, "dealer": 1, "steps": []}})
    for _ in range(8):
        actor = next_actor(session.game)
        session._step(actor, session.game.legal_actions(actor)[0])
    kong = next(a for a in session.game.legal_actions(1) if a.kong_kind is GangKind.CONCEALED)
    session._step(1, kong)
    review.advance()
    pid = review.position_id
    review.mark({"position_id": pid, "status": "correct"})
    row = review.export_reviews()[0]
    assert row["public_view"]["seats"][1]["melds"][0]["tiles"] == ["9W"] * 4
    snap = row["decision_snapshot"]
    assert snap["public"]["events"][0]["tile"] == "9W"
    assert snap["public"]["events"][0]["kong_income"] == 6
    assert snap["public"]["players"][1]["concealed_hand"]["value"] is None
    assert snap["beliefs"]["tile_location"][8]["unresolved_count"] == 0
    for _ in range(80):
        if review.state.finished:
            break
        review.act(review.position_id, review.view()["review_context"]["recommended_action_ids"][0])
    assert review.state.finished
    assert review.view(pid)["decision_snapshot"] == snap


def test_core_only_breaks_close_ties_without_shape_fan_or_risk_regression():
    snap = snapshot(position("1B 2B 3B 4B 5B 6B 1T 2T 3T 7T 8T 9T 8B 7B"))
    first, second = snap.candidates["table"].candidates[:2]
    first = replace(first, future=replace(first.future, wall_draw_probability=.12),
                    defense=replace(first.defense, multi_ron_probability=.03))
    second = replace(second, hand_shape=first.hand_shape, future=replace(first.future, wall_draw_probability=.15),
                     defense=replace(first.defense, multi_ron_probability=.02))
    a = dict(action_id=first.action_id, ev_score=1., ev_fan=0., shanten_after=1)
    b = dict(a, action_id=second.action_id, ev_score=.96)
    def choose(alt=second, lead=a, follow=b):
        return select_discard([lead, follow], [first, alt], mode="balanced")[0]
    assert choose() == second.action_id
    assert choose(follow=dict(b, ev_score=.8)) == first.action_id
    assert choose(follow=dict(b, ev_fan=-.1)) == first.action_id
    assert choose(lead=dict(a, ev_push=True)) == first.action_id
    assert choose(replace(second, defense=replace(second.defense, multi_ron_probability=.04))) == first.action_id
    assert choose(replace(second, hand_shape=replace(second.hand_shape, post_shanten=3))) == first.action_id


def test_close_discard_tie_preserves_live_concealed_triplet_for_future_kong():
    game = position(
        "3W 3W 4W 9W 9W 4T 5T 5T 7T 8T 8T 9T 9T 9T"
    )
    game.state.void_suits = [Suit.BING, Suit.TIAO, Suit.WAN, Suit.BING]
    game.state.wall = game.state.wall[:41]
    game.state.last_drawn[0] = parse_tile("9T")
    snap = snapshot(game)
    table = snap.candidates["table"]
    triplet = table.by_action_id(parse_tile("9T").index)
    assert triplet.extensions["breaks_concealed_triplet"] is True
    assert triplet.extensions["kong_fourth_expected_wall_copies"] > 0.25

    rows = [
        {"action_id": parse_tile("9T").index, "ev_score": 0.42, "ev_fan": 0.22, "shanten_after": 1},
        {"action_id": parse_tile("4T").index, "ev_score": 0.38, "ev_fan": 0.22, "shanten_after": 1},
    ]
    pick, reason = select_discard(rows, list(table.candidates), mode="pursue_big_hand")
    assert pick == parse_tile("4T").index
    assert reason == "preserve_triplet_kong"


def test_policy_single_way_route_keeps_target_suit_when_off_suit_discards_exist():
    game = Game(seed=243)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [Suit.TIAO, Suit.BING, Suit.BING, Suit.BING]
    state.hands[0] = Hand.from_strings(
        "1B 2B 3B 4B 5B 6B 7B 8B 8B 9B 1W 1W 2W 5W".split()
    )
    state.wall = state.wall[:40]
    snap = snapshot(game)
    assist = snap.derived["big_hand_assist"]
    assert assist.single_way is True
    advice = recommend(snap)
    table = snap.candidates["table"]
    first_tile = table.by_action_id(advice["recommended_action_ids"][0]).action["tile"]
    assert first_tile.endswith("W")
    assert advice["arbitration"]["reason"] == "single_way_big_hand_wait_priority"


def test_policy_single_way_uses_legacy_wait_ev_within_target_suit(monkeypatch):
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
    snap = snapshot(game)
    monkeypatch.setattr(
        "decision_strategy.policy.PlayAnalysis.discards",
        lambda self: [
            {"index": parse_tile("1T").index, "ev_score": 4.15},
            {"index": parse_tile("4T").index, "ev_score": 3.79},
            {"index": parse_tile("3T").index, "ev_score": 3.76},
        ],
    )
    advice = recommend(snap)
    assert advice["recommended_action_ids"][0] == parse_tile("1T").index
    assert advice["arbitration"]["reason"] == "single_way_big_hand_wait_priority"
