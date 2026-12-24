from dataclasses import replace

from decision_core.adapters.from_engine import from_engine
from decision_review.session import DecisionReviewSession
from decision_strategy.endgame import EnumerationLimits, enumerate_endgame
from engine.hand import Hand
from engine.meld import Meld, MeldKind
from engine.state import GameState
from engine.tiles import Suit, full_wall, parse_tile
from policies.rule_policy import RulePolicy


def small_table(last_tiles, wall=()):
    """Three opponents each need a single tile to complete their pair."""
    hands = [Hand.from_strings(["1W", "2W", "3W", "4W", "5W", "6W", "7W"] * 2)]
    for single, group in zip(last_tiles, ("1234T", "1234B", "5678B")):
        hand = Hand.from_strings([single])
        for rank in group[:-1]:
            tile = parse_tile(rank + group[-1])
            if tile == parse_tile("1T"):
                hand.add_meld(Meld(MeldKind.KONG, (tile,) * 4, exposed=False))
            else:
                hand.add_meld(Meld(MeldKind.PONG, (tile,) * 3, exposed=True))
        hands.append(hand)
    rest = full_wall()
    for hand in hands:
        for tile in hand.tiles():
            rest.remove(tile)
        for meld in hand.melds:
            for tile in meld.tiles:
                rest.remove(tile)
    wall = list(map(parse_tile, wall))
    for tile in wall:
        rest.remove(tile)
    state = GameState(hands, wall, phase="play", rivers=[rest[i::4] for i in range(4)],
                      void_suits=[Suit.BING, Suit.WAN, Suit.WAN, Suit.WAN])
    return from_engine(state, 0, legal_actions=[{"kind": "discard", "tile": "1W"}]).public


def test_exact_counts_ignore_hidden_locations_and_wall_order():
    public = small_table(["5T", "6T", "7T"], ["8W", "9W"])
    result = enumerate_endgame(public)
    assert result == enumerate_endgame(small_table(["7T", "5T", "6T"], ["9W", "8W"]))
    assert result["status"] == "complete"
    assert (result["worlds"], result["walls"]) == (6, 1)
    assert len(result["allocations"]) == 6
    assert result["certain_wall"] == ["8W", "9W"]
    assert all(s["no_wall_outs"] == 6 and s["wait_groups"] == 3 for s in result["seats"])


def test_empty_wall_duplicate_tiles_and_dead_waits():
    result = enumerate_endgame(small_table(["5T", "5T", "6T"]))
    assert (result["worlds"], result["walls"]) == (3, 1)
    assert result["suit_ranges"] == [[0, 0]] * 3
    assert all(s["compatible"] == 2 for s in result["seats"])
    assert all(r["wall"] == [] for r in result["allocations"])


def test_aborts_never_publish_a_partial_count():
    public = small_table(["5T", "6T", "7T"], ["8W"])
    assert enumerate_endgame(public, EnumerationLimits(wall=0)) is None
    assert enumerate_endgame(public, EnumerationLimits(worlds=6))["worlds"] == 6
    for limits, reason in [(EnumerationLimits(worlds=5), "worlds"),
                           (EnumerationLimits(hands_per_seat=1), "hands"),
                           (EnumerationLimits(pairs=1), "pairs")]:
        result = enumerate_endgame(public, limits)
        assert result == {"status": "limit", "reason": reason, "limit": limits.worlds}
    assert enumerate_endgame(small_table(["5T", "6T", "9W"])) == {"status": "no_match"}
    inconsistent = replace(public, wall_count=replace(public.wall_count, value=0))
    assert enumerate_endgame(inconsistent) == {"status": "incomplete"}


def test_review_hand_181_counts_and_history(tmp_path):
    session = DecisionReviewSession(RulePolicy(), ai_name="rule", log_dir=tmp_path, rng_seed=7)
    session.game_session.new_hand(1514526301)
    assert session.view()["review_context"]["endgame_enumeration"] is None
    for action in [304, 139, 3, 9, 0, 3, 26, 4, 17, 6, 23, 8, 6, 18, 19]:
        session.act(session.position_id, action)
    pos = session.position_id
    data = session.view()
    assert (data["view"]["step"], data["view"]["wall"]) == (181, 8)
    result = data["review_context"]["endgame_enumeration"]
    assert result["worlds"] == 10_482 and result["walls"] == 2_604
    assert "allocations" not in result
    assert [(s["independent"], s["compatible"]) for s in result["seats"]] == [
        (842, 257), (106, 73), (319, 51)]
    remaining = result["seats"][2]
    assert remaining["wait_groups"] == 19 and remaining["no_wall_outs"] == 10_482
    assert sum(g["hands"] for g in remaining["waits"]) == 51
    assert result["suit_ranges"] == [[3, 4], [1, 4], [1, 4]]
    session.act(pos, 42)
    session.act(session.position_id, 23)
    assert session.view()["review_context"]["endgame_enumeration"]["worlds"] == 995
    assert session.view(pos)["review_context"]["endgame_enumeration"] == result
    session.mark({"position_id": pos, "status": "uncertain"})
    assert session.export_reviews()[0]["endgame_enumeration"] == result
