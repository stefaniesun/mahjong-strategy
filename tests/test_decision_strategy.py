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


def test_policy_single_way_route_keeps_target_suit_via_calibrated_ev():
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
    assert advice["arbitration"]["reason"] != "single_way_big_hand_wait_priority"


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
            {"index": parse_tile("1T").index, "ev_score": 4.15, "ev_fan": 0.0, "shanten_after": 0},
            {"index": parse_tile("4T").index, "ev_score": 3.79, "ev_fan": 0.0, "shanten_after": 0},
            {"index": parse_tile("3T").index, "ev_score": 3.76, "ev_fan": 0.0, "shanten_after": 0},
        ],
    )
    advice = recommend(snap)
    assert advice["recommended_action_ids"][0] == parse_tile("1T").index
    assert advice["arbitration"]["reason"] == "ev_gap"


def test_policy_does_not_short_circuit_tenpai_into_single_way_flush():
    game = Game(seed=246)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [Suit.TIAO, Suit.BING, Suit.BING, Suit.BING]
    # 10 BING + 4 WAN: discarding 9B keeps immediate 0-shanten two-sided tenpai (waits 3W/6W),
    # while cutting any WAN breaks tenpai into 1-shanten at shallow wall=18.
    state.hands[0] = Hand.from_strings(
        "1B 2B 3B 4B 5B 6B 7B 8B 9B 9B 1W 1W 4W 5W".split()
    )
    state.wall = state.wall[:18]
    snap = snapshot(game)
    assert snap.derived["big_hand_assist"].single_way is True
    advice = recommend(snap)
    table = snap.candidates["table"]
    first_tile = table.by_action_id(advice["recommended_action_ids"][0]).action["tile"]
    assert first_tile == "9B"
    assert advice["disagreement"] is False


def test_play_analysis_applies_discard_neighbor_evidence_to_defense_risk():
    """Stage B regression: PlayAnalysis wires P17-B1/P16-A early-isolated vs late-tedashi
    neighbor factors into defense deal-in risk without disturbing own-genbutsu."""
    from decision_strategy.tactics import PlayAnalysis

    game = Game(seed=251)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [Suit.WAN, Suit.WAN, Suit.WAN, Suit.WAN]
    # Hero holds 3T (neighbor of seat 1's early 2T), 4B (neighbor of seat 1's late tedashi 5B),
    # and 2T (seat 1's own genbutsu).
    state.hands[0] = Hand.from_strings("2T 3T 4B 6B 7B 8B 9B 1T 5T 6T 7T 8T 9T 9T".split())
    state.rivers[1] = [parse_tile(c) for c in ("2T", "9T", "1B", "9B", "5B")]
    state.event_log = [
        {"seq": 0, "type": "discard", "player": 1, "tile": "2T", "mode": "tedashi"},
        {"seq": 1, "type": "discard", "player": 1, "tile": "9T", "mode": "tedashi"},
        {"seq": 2, "type": "discard", "player": 1, "tile": "1B", "mode": "tedashi"},
        {"seq": 3, "type": "discard", "player": 1, "tile": "9B", "mode": "tedashi"},
        {"seq": 4, "type": "discard", "player": 1, "tile": "5B", "mode": "tedashi"},
    ]
    snap = snapshot(game)
    view = assistant_view(snap.public)
    base = PlayAnalysis(view)
    enhanced = PlayAnalysis(view, discard_evidence=snap.derived["opponent_discard_evidence"])

    idx_3t, idx_4b, idx_2t = (parse_tile(c).index for c in ("3T", "4B", "2T"))
    # Neighbor of early isolated 2T (3T) becomes safer; neighbor of late tedashi 5B (4B) becomes riskier;
    # seat 1's own genbutsu (2T) stays identical.
    assert enhanced.risks[idx_3t] < base.risks[idx_3t]
    assert enhanced.risks[idx_4b] > base.risks[idx_4b]
    base_s1_2t = next(e["dealin_prob"] for r in base.danger if r["tile"] == "2条" for e in r["per_opponent"] if e["seat"] == 1)
    enh_s1_2t = next(e["dealin_prob"] for r in enhanced.danger if r["tile"] == "2条" for e in r["per_opponent"] if e["seat"] == 1)
    assert enh_s1_2t == pytest.approx(base_s1_2t)


def test_play_analysis_applies_swap_floor_adj_neighbors_without_double_counting_floor():
    """D32-B regression: PlayAnalysis boosts unmodeled ADJ1/ADJ2 neighbors of kept swap tiles
    (without double-counting FLOOR/SHAPE2 already boosted by opponent_read or disturbing far tiles)."""
    from assistant.danger import analyze_danger
    from decision_strategy.tactics import PlayAnalysis

    game = Game(seed=257)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.swap_direction = 1  # actor 0 -> recipient (0 - 1) % 4 = 3
    state.swap_choices = [
        (parse_tile("1T"), parse_tile("4T"), parse_tile("4T")),
        (parse_tile("1W"), parse_tile("2W"), parse_tile("3W")),
        (parse_tile("1B"), parse_tile("2B"), parse_tile("3B")),
        (parse_tile("7W"), parse_tile("8W"), parse_tile("9W")),
    ]
    state.void_suits = [Suit.WAN, Suit.WAN, Suit.WAN, Suit.WAN]
    # Hero holds 4T (FLOOR), 5T (ADJ1 of 4T), 6T (ADJ2 of 4T), 8T (FAR), and 9T (FAR).
    state.hands[0] = Hand.from_strings("4T 5T 6T 8T 9T 2B 3B 4B 5B 6B 7B 8B 9B 9B".split())
    state.rivers[3] = [parse_tile(c) for c in ("1W", "2W", "3W", "2B", "8B")]
    snap = snapshot(game)
    view = assistant_view(snap.public)
    analysis = PlayAnalysis(view)
    raw_danger, _ = analyze_danger(view, analysis.counts, analysis.winners, analysis.floors, opponent_reads=analysis.reads)

    def seat3_prob(danger_rows, tile_label):
        return next(e["dealin_prob"] for r in danger_rows if r["tile"] == tile_label for e in r["per_opponent"] if e["seat"] == 3)

    # FLOOR (4T) and FAR (8T) remain untouched (no double-counting, no artificial FAR discount)
    assert seat3_prob(analysis.danger, "4条") == pytest.approx(seat3_prob(raw_danger, "4条"), abs=1e-4)
    assert seat3_prob(analysis.danger, "8条") == pytest.approx(seat3_prob(raw_danger, "8条"), abs=1e-4)
    # ADJ1 (5T) and ADJ2 (6T) get their calibrated boosts (~1.32x and ~1.30x)
    assert seat3_prob(analysis.danger, "5条") > seat3_prob(raw_danger, "5条") * 1.25
    assert seat3_prob(analysis.danger, "6条") > seat3_prob(raw_danger, "6条") * 1.25
    # Verify structured risk_adjustments tags are recorded for UI surfacing
    rec = recommend(snap)
    by_action = {r["action_id"]: r for r in rec["discards"]}
    adj_5t = by_action[parse_tile("5T").index].get("risk_adjustments") or []
    adj_6t = by_action[parse_tile("6T").index].get("risk_adjustments") or []
    assert any(a["seat"] == 3 and a["kind"] == "swap_floor_adj1" and a["factor"] > 1.2 for a in adj_5t)
    assert any(a["seat"] == 3 and a["kind"] == "swap_floor_adj2" and a["factor"] > 1.2 for a in adj_6t)


def test_haidi_last_wall_discard_preserves_dead_tenpai_and_doubles_dealin_loss():
    """B29-A1 regression: at wall_count == 0 (last discard before chajiao),
    1) _endgame_chajiao_state stays active (not off-by-one 0 < wall) with 0 dead-wait penalty;
    2) keeping a dead tenpai (sh==0, live==0) via safe tile beats throwing a dangerous tile
       for a fake wide wait (no future draws exist at wall==0), and draw_was_last doubles deal-in loss."""
    from decision_strategy.tactics import PlayAnalysis

    game = Game(seed=263)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.wall = []  # wall_count == 0 (haidi last discard!)
    state.current_draw_last_wall = True
    state.void_suits = [Suit.WAN, Suit.WAN, Suit.WAN, Suit.WAN]
    # Hero holds 123T 456T 789T 22B 5B 8B -> discarding 5B waits 8B (all 4 8B dead -> dead wait!),
    # discarding 8B waits 5B (live wait, but 8B is dangerous to seat 1/2/3 while 5B is genbutsu!).
    # Make all 3 other copies of 8B visible? Better: 4 copies of 9B visible, hero holds 22B 5B 7B 8B?
    # Simplest: hero holds 123T 456T 789T 22B 5B 7B 8B -> 14 tiles? Count: 9+2+3=14!
    # Discarding 5B -> 22B + 78B waits 6B/9B; put all 4 6B & 9B in rivers -> DEAD wait!
    # Discarding 8B -> 22B + 57B waits 6B (dead); instead hero holds 123T 456T 789T 22B 5B 8B + 5B?
    # Even cleaner: 123T 456T 789T 45B 88B 5B (14 tiles):
    # - Discard 5B (genbutsu for all opps!) -> 45B + 88B waits 3B/6B (put all 4 3B & 6B in rivers -> dead wait sh=0, live=0!)
    # - Discard 4B (live dangerous tile!) -> 55B + 88B waits 5B/8B (live wait sh=0, live>0!)
    state.hands[0] = Hand.from_strings("1T 2T 3T 4T 5T 6T 7T 8T 9T 4B 5B 5B 8B 8B".split())
    state.rivers[1] = [parse_tile(c) for c in ("1W", "3B", "3B", "6B", "6B", "5B")]
    state.rivers[2] = [parse_tile(c) for c in ("2W", "3B", "3B", "6B", "6B", "5B")]
    state.rivers[3] = [parse_tile(c) for c in ("3W", "1T", "9T", "5B")]
    snap = snapshot(game)
    view = assistant_view(snap.public)
    analysis = PlayAnalysis(view)
    opts = {o["tile"]: o for o in analysis.discards()}

    # At wall==0, 5B (genbutsu -> dead wait 3B/6B) MUST strictly beat 4B (dangerous -> live wait 5B/8B)
    assert opts["5筒"]["shanten_after"] == 0
    assert opts["5筒"]["live"] == 0
    assert opts["4筒"]["shanten_after"] == 0
    assert opts["4筒"]["live"] > 0
    assert opts["5筒"]["ev_score"] > opts["4筒"]["ev_score"]
    # And draw_was_last=True produces strictly higher exp_dealin_loss on 4B than draw_was_last=False
    state.current_draw_last_wall = False
    snap_no_haidi = snapshot(game)
    opts_no_haidi = {o["tile"]: o for o in PlayAnalysis(assistant_view(snap_no_haidi.public)).discards()}
    assert opts["4筒"]["ev_exp_dealin_loss"] > opts_no_haidi["4筒"]["ev_exp_dealin_loss"] * 1.5


def test_review_ui_static_assets_reflect_upgraded_engine():
    from pathlib import Path

    static_dir = Path(__file__).resolve().parents[1] / "decision_review" / "static"
    analysis_js = (static_dir / "analysis.js").read_text(encoding="utf-8")
    strategy_js = (static_dir / "strategy.js").read_text(encoding="utf-8")
    table_js = (static_dir / "table.js").read_text(encoding="utf-8")
    classic_js = (static_dir / "classic.js").read_text(encoding="utf-8")
    analysis_css = (static_dir / "analysis.css").read_text(encoding="utf-8")
    table_css = (static_dir / "table.css").read_text(encoding="utf-8")
    assert "尚未用它约束持牌概率" not in analysis_js
    assert "概率尚未校准" not in analysis_js
    assert "expected_dealin_cost" in analysis_js
    assert "passed_since_tedashi" in analysis_js
    assert "haidiBanner" in analysis_js
    assert "握换出缺门" in analysis_js
    assert "safetyMeter" in analysis_js and "safetyPill" in analysis_js
    assert "opponentRhythm" in analysis_js and "enumInsightsHtml" in analysis_js
    assert "opponentsMonitorPanel" in analysis_js
    assert "sevenPairsStatus" in table_js
    assert "双响胡" in classic_js
    assert "safetyForCandidate" in table_js and "riskColors" in table_js and "pureSuitStatus" in table_js
    assert "hand-safe" in classic_js and ".hand-safe" in table_css
    assert "flush-chip" in classic_js and ".flush-chip" in table_css
    assert "risk_adjustments" in strategy_js
    assert "战术基线分" in strategy_js
    assert ".haidi-banner" in analysis_css and ".exact-cost" in analysis_css and ".adj-chip" in analysis_css
    assert ".safe-pill" in analysis_css and ".safe-track" in analysis_css
    assert ".enum-insights" in analysis_css and ".rhythm-banner" in analysis_css
    assert ".flush-monitor" in analysis_css and ".opp-flush-row" in analysis_css


def test_two_shanten_lookahead_preserves_independent_pair_over_narrow_collapse():
    """2-shanten 2-step lookahead regression (3-batch 6,400-deal verified, OOS +46 pts, W:L=45:33, blowups -6):
    On 1W 2W 2W 7W 7W 9W + 1T 2T 2T 4T 6T 7T 8T 9T (void=B, two opps void=W), breaking the 7W pair
    collapses next-step 1-shanten outs (8.33 vs 10.25); keeping 77W by discarding 9W strictly wins in discard_v2."""
    import dataclasses
    from assistant.discard_v2 import DEFAULT_DISCARD_V2_CONFIG, score_discard_candidates_v2
    from assistant.own_hand import analyze_own_hand, build_own_hand
    from decision_strategy.tactics import PlayAnalysis

    game = Game(seed=3)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [Suit.BING, Suit.WAN, Suit.WAN, Suit.TIAO]
    state.hands[0] = Hand.from_strings("1W 2W 2W 7W 7W 9W 1T 2T 2T 4T 6T 7T 8T 9T".split())
    state.hands[1].add_meld(Meld(MeldKind.PONG, (parse_tile("6B"),) * 3, exposed=True, from_player=0))
    state.rivers[0] = [parse_tile("4B")]
    state.rivers[1] = [parse_tile(c) for c in ("8W", "7W", "1W")]
    state.rivers[2] = [parse_tile(c) for c in ("4W", "5W", "6W")]
    state.rivers[3] = [parse_tile(c) for c in ("1T", "5T", "7T")]
    state.wall = [parse_tile("3B")] * 45
    snap = snapshot(game)
    rec = recommend(snap)
    by_id = {c.action_id: c.action["tile"] for c in snap.candidates["table"].candidates if c.kind == "discard"}
    assert by_id[rec["legacy_action_id"]] == "9W"
    pa = PlayAnalysis(assistant_view(snap.public))
    opts = {o["tile"]: o for o in pa.discards()}
    assert opts["9万"]["ev_score"] > opts["7万"]["ev_score"]
    # Confirm disabling w_good_wait_2sh reverts to 7W > 9W
    info, _ = analyze_own_hand(
        pa.state, pa.counts, winners=pa.winners, floors=pa.floors, danger_rows=pa.danger, opp_reads=pa.reads
    )
    no_2sh = {
        o["tile"]: o
        for o in score_discard_candidates_v2(
            pa.state,
            build_own_hand(pa.state),
            pa.counts,
            info["discard_v2_options"],
            pa.danger,
            opp_reads=pa.reads,
            floors=pa.floors,
            config=dataclasses.replace(DEFAULT_DISCARD_V2_CONFIG, w_good_wait_2sh=0.0),
        )
    }
    assert no_2sh["7万"]["ev_score"] > no_2sh["9万"]["ev_score"]


def test_decision_review_settlement_reveals_all_hands_and_patterns_only_after_finish(tmp_path):
    session = DecisionReviewSession(RulePolicy(), ai_name="rule", log_dir=tmp_path, rng_seed=1)
    opening = session.view()
    for seat in opening["view"]["seats"][1:]:
        assert "hand" not in seat
        assert "revealed_hand" not in seat
        assert "settlement_pattern" not in seat
    for _ in range(100):
        data = session.view()
        if data["view"]["finished"]:
            break
        for seat in data["view"]["seats"][1:]:
            assert "revealed_hand" not in seat
        ctx = data["review_context"]
        actions = ctx["candidate_table"]["candidates"]
        ids = [item["action_id"] for item in actions]
        aid = (ctx["recommended_action_ids"] or ids)[0]
        session.act(data["view"]["position_id"], aid)
    final = session.view()
    assert final["view"]["finished"]
    for seat in final["view"]["seats"]:
        assert isinstance(seat["revealed_hand"], list) and len(seat["revealed_hand"]) >= 1
        assert isinstance(seat["settlement_pattern"], str) and seat["settlement_pattern"]
    for seat in final["view"]["seats"][1:]:
        assert "hand" not in seat


def test_winner_beliefs_continues_pure_suit_inference_for_won_opponents():
    from decision_review.session import _winner_beliefs
    from engine.state import WinRecord

    game = Game(seed=11)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [Suit.WAN, Suit.WAN, Suit.BING, Suit.TIAO]
    state.won = [False, True, True, False]
    # Seat 1: won on 6B with two B melds + dumped T in river -> strong pure-suit B winner
    state.hands[1] = Hand.from_strings("3B 4B 5B 7B 7B 9B 9B".split())
    state.hands[1].add_meld(Meld(MeldKind.PONG, (parse_tile("2B"),) * 3, exposed=True, from_player=0))
    state.hands[1].add_meld(Meld(MeldKind.PONG, (parse_tile("8B"),) * 3, exposed=True, from_player=2))
    state.rivers[1] = [parse_tile(c) for c in ("1W", "3W", "4T", "5T", "6T", "7T")]
    state.win_records[1] = WinRecord(tile=parse_tile("6B"), kind="discard", from_player=3)
    # Seat 2: won on 5W with a T meld -> structurally impossible to be pure suit
    state.hands[2] = Hand.from_strings("1W 2W 3W 4W 6W 7W 8W 9W 9W 2T".split())
    state.hands[2].add_meld(Meld(MeldKind.PONG, (parse_tile("3T"),) * 3, exposed=True, from_player=0))
    state.win_records[2] = WinRecord(tile=parse_tile("5W"), kind="discard", from_player=0)
    state.win_order = [1, 2]

    snap = snapshot(game)
    wbs = {row["player_id"]: row for row in _winner_beliefs(snap)}
    assert 1 in wbs and 2 in wbs
    assert wbs[1]["pure_suit"][2] >= 0.70
    assert wbs[1]["pure_suit"][0] == 0.0 and wbs[1]["pure_suit"][1] == 0.0
    assert wbs[1]["expected_suit_counts"][2] >= 4.5
    assert wbs[2]["pure_suit"] == [0.0, 0.0, 0.0]


def test_winner_beliefs_proves_certain_5b_when_6b_and_8b_exhausted():
    """Hand 2 regression: Seat 2 won on 6B with 3 melds (8B/1T/1B); hero holds 6B pong (4th 6B is win tile)
    and 8B is exhausted -> only 456B or 567B can form the winning meld, proving 100% certain 5B."""
    from decision_review.session import _winner_beliefs
    from engine.state import WinRecord

    game = Game(seed=12)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [Suit.WAN, Suit.WAN, Suit.WAN, Suit.TIAO]
    state.won = [False, False, True, False]
    state.hands[0] = Hand.from_strings("2T 3T 4T 5T 5T 7T 8T 9T".split())
    state.hands[0].add_meld(Meld(MeldKind.PONG, (parse_tile("6B"),) * 3, exposed=True, from_player=3))
    state.hands[0].add_meld(Meld(MeldKind.PONG, (parse_tile("4B"),) * 3, exposed=True, from_player=3))
    state.hands[2] = Hand.from_strings("4B 5B 9T 9T".split())
    state.hands[2].add_meld(Meld(MeldKind.PONG, (parse_tile("8B"),) * 3, exposed=True, from_player=3))
    state.hands[2].add_meld(Meld(MeldKind.PONG, (parse_tile("1T"),) * 3, exposed=True, from_player=1))
    state.hands[2].add_meld(Meld(MeldKind.PONG, (parse_tile("1B"),) * 3, exposed=True, from_player=1))
    state.rivers[1] = [parse_tile("6B")]
    state.rivers[3] = [parse_tile("8B")]
    state.win_records[2] = WinRecord(tile=parse_tile("6B"), kind="discard", from_player=1)
    state.win_order = [2]

    snap = snapshot(game)
    wbs = {row["player_id"]: row for row in _winner_beliefs(snap)}
    assert wbs[2]["certain_tiles"] == ["5B"]


def test_winner_beliefs_counts_ponged_discards_not_just_remaining_river():
    """Hand 5 Step 165 regression: Seat 3 discarded 5 Bing tiles (3 of which were ponged out of state.rivers[3]),
    made 2 Wan melds (777W, 9999W), discarded two overflow 8W, and self-drew 3W. _winner_beliefs must read full
    public discard events (`pv.discards`) rather than `pv.river` so Wan pure-suit probability stays high (>=0.65)."""
    from decision_core import build_decision_snapshot
    from decision_core.types import PublicEvent
    from decision_review.session import _winner_beliefs
    from engine.state import WinRecord

    game = Game(seed=15)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [Suit.WAN, Suit.WAN, Suit.TIAO, Suit.TIAO]
    state.won = [False, False, False, True]
    state.hands[3] = Hand.from_strings("1W 2W 4W 5W 6W 2W 2W".split())
    state.hands[3].add_meld(Meld(MeldKind.PONG, (parse_tile("7W"),) * 3, exposed=True, from_player=1))
    state.hands[3].add_meld(Meld(MeldKind.KONG, (parse_tile("9W"),) * 4, exposed=True, from_player=2))
    # Only 2 Bing tiles left physically in state.rivers[3] because 9B, 7B, 2B were ponged away!
    state.rivers[3] = [parse_tile(c) for c in ("5T", "1B", "5B", "8T", "4T", "8W", "4T", "8W")]
    state.hands[1].add_meld(Meld(MeldKind.PONG, (parse_tile("9B"),) * 3, exposed=True, from_player=3))
    state.hands[2].add_meld(Meld(MeldKind.PONG, (parse_tile("7B"),) * 3, exposed=True, from_player=3))
    state.hands[2].add_meld(Meld(MeldKind.PONG, (parse_tile("2B"),) * 3, exposed=True, from_player=3))
    state.win_records[3] = WinRecord(tile=parse_tile("3W"), kind="self_draw", from_player=None)
    state.win_order = [3]

    events = [
        PublicEvent(kind="discard", player_id=3, sequence=i, tile=t, mode=m)
        for i, (t, m) in enumerate([
            ("5T", "tedashi"), ("9B", "tedashi"), ("1B", "tedashi"),
            ("7B", "tsumogiri"), ("5B", "tedashi"), ("8T", "tsumogiri"),
            ("4T", "tsumogiri"), ("8W", "tedashi"), ("4T", "tsumogiri"),
            ("8W", "tsumogiri"), ("2B", "tsumogiri"),
        ])
    ] + [PublicEvent(kind="self_draw", player_id=3, sequence=11, tile="3W")]

    snap = build_decision_snapshot(state, 0, legal_actions=[], public_events=events)
    wbs = {row["player_id"]: row for row in _winner_beliefs(snap)}
    assert wbs[3]["pure_suit"][0] >= 0.65


def test_known_swapped_other_suit_tiles_rule_out_current_pure_suit():
    """Hand 6 Step 106 regression: Seat 0 swapped ['1W','2W','5W'] to Seat 2 (swap_direction=2).
    Seat 2 only discarded 1W and still holds 2W and 5W in concealed hand (7 tiles) while melding 4B kong + 2B pong.
    Holding 2 known Wan tiles proves Seat 2 is 0.0% currently Bing pure-suit and >=2/7 Wan in suit_distribution."""
    from decision_core import build_decision_snapshot

    game = Game(seed=16)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.swap_direction = 2
    state.swap_choices = [
        (parse_tile("1W"), parse_tile("2W"), parse_tile("5W")),
        (parse_tile("3T"), parse_tile("4T"), parse_tile("5T")),
        (parse_tile("1W"), parse_tile("6W"), parse_tile("9W")),
        (parse_tile("3B"), parse_tile("5B"), parse_tile("7B")),
    ]
    state.void_suits = [Suit.TIAO, Suit.WAN, Suit.TIAO, Suit.BING]
    state.hands[2] = Hand.from_strings("2W 3W 4W 5W 5W 6B 6B".split())
    state.hands[2].add_meld(Meld(MeldKind.KONG, (parse_tile("4B"),) * 4, exposed=True, from_player=1))
    state.hands[2].add_meld(Meld(MeldKind.PONG, (parse_tile("2B"),) * 3, exposed=True, from_player=1))
    state.rivers[2] = [parse_tile(c) for c in ("5T", "9T", "8T", "4T", "8B", "1W", "1T", "2T", "7W")]

    snap = build_decision_snapshot(state, 0, legal_actions=game.legal_actions(0))
    ht2 = next(x for x in snap.beliefs["opponent_hand_type"] if x.player_id == 2)
    hs2 = next(x for x in snap.beliefs["opponent_hand_structure"] if x.player_id == 2)
    assert ht2.pure_suit[2] == 0.0
    assert hs2.suit_distribution[0] >= 2.0 / 7.0 - 1e-6




def test_exposed_kong_dead_bridge_trap_prefers_pong_to_preserve_sequence():
    """Hand 1 Step 79 regression (4,000-deal paired verified: +33 pts, W:L=10:7, +10 wins, -8 deal-ins, -2 blowups):
    Holding 668W + 23334T + 77899T (void=B), an exposed kong on 3T leaves a dead 24T kanchan (0 copies of 3T left)
    with only 1 real useful kind (8T). advise_kong demotes kong to '权衡' so recommend() falls through to PONG 3T."""
    game = Game(seed=13)
    state = game.reset()
    state.phase = "play"
    state.current_player = 3
    state.void_suits = [Suit.BING, Suit.WAN, Suit.TIAO, Suit.TIAO]
    state.won = [False, False, True, False]
    state.hands[0] = Hand.from_strings("6W 6W 8W 2T 3T 3T 3T 4T 7T 7T 8T 9T 9T".split())
    state.rivers[3] = [parse_tile(c) for c in ("8B", "9B", "4T", "9W", "3T")]
    state.wall = [parse_tile("1B")] * 32
    state.pending_discard = PendingDiscard(discarder=3, tile=parse_tile("3T"))
    state.pending_passers = [1]
    snap = snapshot(game)
    rec = recommend(snap)
    by_id = {c.action_id: c.action for c in snap.candidates["table"].candidates if c.legal}
    picked = by_id[rec["recommended_action_ids"][0]]
    assert picked["kind"] == "pong" and picked["tile"] == "3T"
    kong_tactic = next(t for t in rec["tactics"] if t.get("kind") == "exposed")
    assert kong_tactic["verdict"] == "权衡" and "死嵌" in kong_tactic["summary"]


def test_added_kong_immediate_respects_endgame_rob_kong_guard_and_late_unready_guard():
    """Verify two added-kong guards:
    1) Endgame `rob_kong_guard` must also intercept immediate added kongs (`verdict == '建议明杠'`);
    2) `advise_kong` must warn (`慎杠`) on late far-unready (`wall<=12, sh_after>=2`) added kongs."""
    from dataclasses import replace
    from assistant.state import MeldView
    from assistant.tactics import advise_kong
    from tests.assistant_fixtures import make_state
    from engine.tiles import full_wall, tile_to_str

    # 1) Endgame rob_kong_guard on immediate added kong (`own_last_drawn == '2B'` -> verdict '建议明杠')
    game = Game(seed=271)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [Suit.TIAO, Suit.WAN, Suit.WAN, Suit.WAN]
    state.hands[0] = Hand.from_strings("2B 4B 5B 6B 7B 8B 9B 3W 3W 5W 6W".split())
    state.hands[0].add_meld(Meld(MeldKind.PONG, (parse_tile("2B"),) * 3, exposed=True, from_player=1))
    state.last_drawn[0] = parse_tile("2B")
    state.wall = [parse_tile("1T")] * 8
    snap = snapshot(game)
    fake_endgame = {
        "status": "complete",
        "kong_lookahead": {
            "added:2B": {
                "rob_kong_prob": 0.45,
                "next_draw_zimo_prob": 0.0,
                "post_kong_safe_tenpai_prob": 1.0,
                "kong_win_prob": 0.0,
                "denies_last_wall": False,
            }
        },
    }
    rec = recommend(snap, endgame=fake_endgame)
    kong_tactic = next(t for t in rec["tactics"] if t.get("kind") == "added")
    assert kong_tactic.get("endgame_override") == "rob_kong_guard"
    assert kong_tactic["verdict"] == "不建议明杠"
    assert rec["source"] != "kong"

    # 2) Late far-unready (`wall<=12, sh_after>=2`) added kong triggers `慎杠`
    own = "1T 3T 6T 9T 1B 4B 7B 9B 2B 2B 5T".split()
    rem = [tile_to_str(t) for t in full_wall()]
    for t in own + ["5T"] * 3:
        rem.remove(t)
    rv = rem[: len(rem) - 49]  # wall=10 + 39 hidden
    st_late = make_state(
        own,
        voids={0: "W", 1: "W", 2: "T", 3: "B"},
        melds={0: [MeldView(kind="pong", tile="5T")]},
        rivers={1: rv[:16], 2: rv[16:32], 3: rv[32:]},
        hidden={1: 13, 2: 13, 3: 13},
    )
    assert st_late.wall_count == 10
    st_late = replace(st_late, own_last_drawn="5T")
    h = Hand.from_strings(own)
    h.add_meld(Meld(MeldKind.PONG, (parse_tile("5T"),) * 3, exposed=True, from_player=1))
    res = advise_kong(st_late, h, parse_tile("5T"), "added", sh_before=2, sh_after=2, opp_reads={})
    assert res["verdict"] == "慎杠"


def test_neural_advisor_zeroes_mathematically_impossible_dealin_tiles():
    """Public combinatorial zero-dealin guard:
    1) 9T with unres[9T]==0 and unres[8T]==0 cannot form pair/triplet/7-pairs OR 789 sequence -> 0.0;
    2) 8T with unres[8T]==0, unres[9T]==0, unres[6T]=2, unres[7T]=4 can STILL lose to 67T -> non-zero;
    3) Against a 4-meld tanki opponent (hand.size == 1), 8T with unres[8T]==0 cannot win via 67T -> 0.0."""
    import numpy as np
    from decision_review.neural_advisor import _apply_public_conservation_guards

    game = Game(seed=441)
    state = game.reset()
    state.phase = "play"
    state.current_player = 0
    state.void_suits = [Suit.WAN, Suit.BING, Suit.TIAO, Suit.TIAO]
    # Seat 1 (only non-void Tiao opponent) has 7 concealed tiles (2 pongs)
    state.hands[1] = Hand.from_strings("1W 2W 3W 4W 5W 6T 7T".split())
    state.hands[1].add_meld(Meld(MeldKind.PONG, (parse_tile("8T"),) * 3, exposed=True, from_player=2))
    state.hands[1].add_meld(Meld(MeldKind.PONG, (parse_tile("9T"),) * 3, exposed=True, from_player=3))

    unres = [2] * 27
    unres[16] = 0  # 8T: 4/4 visible
    unres[17] = 0  # 9T: 4/4 visible
    unres[15] = 4  # 7T: live
    unres[14] = 2  # 6T: live
    snap_dict = {"beliefs": {"tile_location": [{"unresolved_count": u} for u in unres]}}

    dealin_raw = np.full(27, 0.15, dtype=np.float32)
    dealin_raw[17] = 0.0364
    dealin_raw[16] = 0.1855
    loc_raw = np.full((27, 4), 0.25, dtype=np.float32)
    tenpai_raw = np.array([0.85, 0.33, 0.87], dtype=np.float32)
    pure_raw = np.full((3, 3), 0.10, dtype=np.float32)

    out = _apply_public_conservation_guards(
        engine_state=state,
        viewer=0,
        dealin_raw=dealin_raw,
        loc_raw=loc_raw,
        tenpai_raw=tenpai_raw,
        pure_raw=pure_raw,
        snapshot_dict=snap_dict,
        enumeration=None,
        winner_beliefs=[],
        known_tiles_by_seat={},
    )
    assert out["dealin_prob"][17] == 0.0
    assert "9T" in out["exact_safe_tiles"]
    assert out["dealin_prob"][16] == pytest.approx(0.1855, abs=1e-4)
    assert "8T" not in out["exact_safe_tiles"]

    # Now Seat 1 has 4 melds (hand.size == 1, tanki only) -> 8T is also 100% safe since unres[8T]==0!
    state.hands[1] = Hand.from_strings(["7T"])
    for code in ("8T", "9T", "1W", "2W"):
        state.hands[1].add_meld(Meld(MeldKind.PONG, (parse_tile(code),) * 3, exposed=True, from_player=2))
    out_tanki = _apply_public_conservation_guards(
        engine_state=state,
        viewer=0,
        dealin_raw=dealin_raw,
        loc_raw=loc_raw,
        tenpai_raw=tenpai_raw,
        pure_raw=pure_raw,
        snapshot_dict=snap_dict,
        enumeration=None,
        winner_beliefs=[],
        known_tiles_by_seat={},
    )
    assert out_tanki["dealin_prob"][16] == 0.0
    assert "8T" in out_tanki["exact_safe_tiles"]











