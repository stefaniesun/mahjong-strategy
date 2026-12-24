"""Regression tests for the 6 mathematical & wiring fixes in decision_core and decision_strategy."""
from __future__ import annotations

from dataclasses import replace

import pytest

from decision_core import build_decision_snapshot
from decision_core.adapters.from_engine import from_engine
from decision_core.big_hand_assist import simulate_big_hand_assist
from decision_core.inference.hand_structure import infer_hand_structures
from decision_core.inference.hand_type_belief import infer_hand_type_beliefs
from decision_core.inference.joint_inference import run_joint_inference
from decision_core.inference.opponent_evidence import analyze_opponent_discard_evidence
from decision_core.inference.suit_pressure import infer_suit_pressure
from decision_core.inference.tile_location import infer_tile_location_beliefs
from decision_core.inference.wait_belief import infer_wait_beliefs
from decision_strategy import recommend
from decision_strategy.discard import select_discard
from decision_strategy.endgame import enumerate_endgame
from engine.game import Game
from engine.hand import Hand
from engine.meld import Meld, MeldKind
from engine.state import GameState
from engine.tiles import Suit, full_wall, parse_tile


def test_tile_location_and_joint_inference_respect_swap_floors():
    game = Game(seed=201)
    state = game.reset()
    state.phase = "play"
    state.void_suits = [Suit.BING, Suit.TIAO, Suit.WAN, Suit.BING]
    state.swap_direction = 3  # (0 - 3) % 4 == 1 (next seat receives player 0's swapped tiles)
    swapped = (parse_tile("1W"), parse_tile("1W"), parse_tile("9W"))
    state.swap_choices = [swapped, (parse_tile("1B"),) * 3, (parse_tile("1T"),) * 3, (parse_tile("2B"),) * 3]
    # Make 2 copies of 1W visible in rivers (not seat 1's river), leaving unresolved=2, both known in seat 1!
    state.hands[0] = Hand.from_strings("2T 3T 4T 5T 6T 7T 8T 9T 2W 3W 4W 5W 6W".split())
    state.rivers[2] = [parse_tile("1W"), parse_tile("1W")]
    state.rivers[1] = []

    public = from_engine(state, perspective_player=0).public
    locs = {item.tile: item for item in infer_tile_location_beliefs(public)}
    assert locs["1W"].unresolved_count == 2
    assert locs["1W"].probabilities["next"] == pytest.approx(1.0)
    assert locs["1W"].probabilities["wall"] == pytest.approx(0.0)
    assert "known swap holding floor" in locs["1W"].evidence

    # Joint inference must preserve the exact swap floor (never dilute below 1.0)
    evidence = analyze_opponent_discard_evidence(public)
    pressure = infer_suit_pressure(public)
    structures = infer_hand_structures(public, pressure, evidence)
    waits = infer_wait_beliefs(public, structures, evidence, tuple(locs.values()))
    hand_types = infer_hand_type_beliefs(public, structures, waits, pressure)
    joint = run_joint_inference(
        public,
        tile_locations=tuple(locs.values()),
        structures=structures,
        waits=waits,
        hand_types=hand_types,
        evidence=evidence,
        budget="deep",
    )
    jlocs = {item.tile: item for item in joint.tile_locations}
    assert jlocs["1W"].probabilities["next"] == pytest.approx(1.0)
    assert jlocs["1W"].probabilities["wall"] == pytest.approx(0.0)

    # Once seat 1 discards one 1W, the floor drops from 2 to 1 (probability >= 1/1 since unresolved=1)
    state.rivers[1] = [parse_tile("1W")]
    state.rivers[2] = [parse_tile("1W")]  # keep total visible=2 so unresolved=2, floor=1 -> P(next) >= 0.5
    public2 = from_engine(state, perspective_player=0).public
    locs2 = {item.tile: item for item in infer_tile_location_beliefs(public2)}
    assert locs2["1W"].unresolved_count == 2
    assert locs2["1W"].probabilities["next"] >= 0.5


def test_genbutsu_discarded_tile_is_strictly_safer_before_and_after_joint_inference():
    game = Game(seed=203)
    state = game.reset()
    state.phase = "play"
    state.void_suits = [Suit.BING, Suit.BING, Suit.TIAO, Suit.WAN]
    # Give player 0 clean hand without 5W or 6W
    state.hands[0] = Hand.from_strings("1T 2T 3T 4T 5T 6T 7T 8T 9T 1W 2W 3W 9W".split())
    # Seat 1 discards 5W; seat 2 discards 6W -> BOTH 5W and 6W have identical visible=1, unresolved=3!
    # For seat 1, 5W is genbutsu (own discard), while 6W is live!
    state.rivers[1] = [parse_tile("5W"), parse_tile("1B"), parse_tile("2B"), parse_tile("3B")]
    state.rivers[2] = [parse_tile("6W"), parse_tile("1T"), parse_tile("2T"), parse_tile("3T")]
    state.rivers[3] = [parse_tile("9W"), parse_tile("8W")]

    public = from_engine(state, perspective_player=0).public
    locs = infer_tile_location_beliefs(public)
    evidence = analyze_opponent_discard_evidence(public)
    pressure = infer_suit_pressure(public)
    structures = infer_hand_structures(public, pressure, evidence)
    waits = infer_wait_beliefs(public, structures, evidence, locs)
    hand_types = infer_hand_type_beliefs(public, structures, waits, pressure)

    w1_before = next(w for w in waits if w.player_id == 1)
    idx_5w, idx_6w = parse_tile("5W").index, parse_tile("6W").index
    assert w1_before.tile_probabilities[idx_5w] < w1_before.tile_probabilities[idx_6w] * 0.25

    joint = run_joint_inference(
        public,
        tile_locations=locs,
        structures=structures,
        waits=waits,
        hand_types=hand_types,
        evidence=evidence,
        budget="deep",
    )
    w1_after = next(w for w in joint.waits if w.player_id == 1)
    assert w1_after.tile_probabilities[idx_5w] < w1_after.tile_probabilities[idx_6w] * 0.25


def test_completion_before_wall_increases_monotonically_with_remaining_wall():
    def _before_wall_at(wall_len: int) -> tuple[float, float]:
        game = Game(seed=205)
        state = game.reset()
        state.phase = "play"
        state.void_suits = [Suit.BING, Suit.BING, Suit.TIAO, Suit.WAN]
        state.rivers[1] = [parse_tile("1B"), parse_tile("2B"), parse_tile("3B"), parse_tile("4B"), parse_tile("5B")]
        state.wall = state.wall[:wall_len]
        public = from_engine(state, perspective_player=0).public
        locs = infer_tile_location_beliefs(public)
        evidence = analyze_opponent_discard_evidence(public)
        pressure = infer_suit_pressure(public)
        structures = infer_hand_structures(public, pressure, evidence)
        waits = infer_wait_beliefs(public, structures, evidence, locs)
        ht = infer_hand_type_beliefs(public, structures, waits, pressure)
        joint = run_joint_inference(
            public, tile_locations=locs, structures=structures, waits=waits, hand_types=ht, evidence=evidence, budget="deep"
        )
        t1_prior = next(x for x in ht if x.player_id == 1).completion_before_wall_probability
        t1_joint = next(x for x in joint.hand_types if x.player_id == 1).completion_before_wall_probability
        return t1_prior, t1_joint

    p_zero, j_zero = _before_wall_at(0)
    p_low, j_low = _before_wall_at(4)
    p_high, j_high = _before_wall_at(56)
    assert p_zero == 0.0 and j_zero == 0.0
    assert p_high > p_low > 0.0
    assert j_high > j_low > 0.0


def test_big_hand_assist_penalizes_contested_suit_and_respects_max_fan():
    game = Game(seed=207)
    state = game.reset()
    state.phase = "play"
    # Everyone voids WAN (safe, high defense_value), nobody voids BING (contested, low defense_value)
    state.void_suits = [Suit.TIAO, Suit.WAN, Suit.WAN, Suit.WAN]
    state.rivers[1] = [parse_tile("1W"), parse_tile("2W"), parse_tile("3W")]
    state.rivers[2] = [parse_tile("4W"), parse_tile("5W"), parse_tile("6W")]
    state.rivers[3] = [parse_tile("7W"), parse_tile("8W"), parse_tile("9W")]
    snap = build_decision_snapshot(state, 0, legal_actions=game.legal_actions(0))
    assist = simulate_big_hand_assist(snap)
    by_route = {r.route: r for r in assist.routes}

    # Contested BING must have higher risk_penalty than heavily-voided WAN
    assert by_route["pure_suit_B"].risk_penalty > by_route["pure_suit_W"].risk_penalty
    # Expected fan must respect Sichuan rule max_fan (default 3)
    max_fan = float(state.rule_config.max_fan)
    assert all(r.expected_fan <= max_fan for r in assist.routes)


def test_endgame_hypergeometric_weights_favor_higher_multiplicity_worlds():
    # Three opponents each need 1 tile to pair (1-tile concealed hands), wall=2.
    # Unseen pool = {5T x2, 6T x3} -> 7 distinct worlds:
    #   1 world:  hands=[6T,6T,6T], wall=[5T,5T]  -> mult proportional to 1/2! = 0.5
    #   3 worlds: hands={5T,6T,6T}, wall=[5T,6T]  -> mult proportional to 1/1! = 1.0 (2x heavier!)
    #   3 worlds: hands={5T,5T,6T}, wall=[6T,6T]  -> mult proportional to 1/2! = 0.5
    # Exact hypergeometric E[wall_5T] = (0.5*2 + 3*1.0*1) / 5.0 = 0.80 (uniform counting gives 5/7 = 0.714!).
    hands = [Hand.from_strings(["1W", "2W", "3W", "4W", "5W", "6W", "7W"] * 2)]
    for single, group in zip(("5T", "6T", "6T"), ("1234T", "1234B", "5678B")):
        hand = Hand.from_strings([single])
        for rank in group[:-1]:
            tile = parse_tile(rank + group[-1])
            hand.add_meld(Meld(MeldKind.PONG, (tile,) * 3, exposed=True))
        hands.append(hand)
    rest = full_wall()
    for hand in hands:
        for t in hand.tiles():
            rest.remove(t)
        for m in hand.melds:
            for t in m.tiles:
                rest.remove(t)
    wall = [parse_tile("5T"), parse_tile("6T")]
    for t in wall:
        rest.remove(t)
    state = GameState(
        hands, wall, phase="play", rivers=[rest[i::4] for i in range(4)],
        void_suits=[Suit.BING, Suit.WAN, Suit.WAN, Suit.WAN],
    )
    public = from_engine(state, 0, legal_actions=[{"kind": "discard", "tile": "1W"}]).public
    res = enumerate_endgame(public)
    assert res["status"] == "complete"
    assert res["worlds"] == 7
    assert sum(res["expected_wall_copies"]) == pytest.approx(2.0, abs=1e-4)
    assert res["expected_wall_copies"][parse_tile("5T").index] == pytest.approx(0.8, abs=1e-4)
    assert res["expected_wall_copies"][parse_tile("6T").index] == pytest.approx(1.2, abs=1e-4)
    # Worlds with [5T, 6T] in wall have exact 2x hypergeometric weight of worlds with [5T, 5T] in wall
    allocs = res["allocations"]
    w_mixed = [a["weight"] for a in allocs if sorted(a["wall"]) == ["5T", "6T"]]
    w_pair = [a["weight"] for a in allocs if a["wall"] == ["5T", "5T"]]
    assert len(w_mixed) == 3 and len(w_pair) == 1
    assert w_mixed[0] == pytest.approx(2.0 * w_pair[0], rel=1e-4)


def test_select_discard_endgame_zero_risk_rescue_and_policy_wiring():
    game = Game(seed=209)
    state = game.reset()
    state.phase = "play"
    state.void_suits = [Suit.WAN, Suit.TIAO, Suit.BING, Suit.WAN]
    state.hands[0] = Hand.from_strings("1B 2B 3B 4B 5B 6B 1T 2T 3T 7T 8T 9T 8B 7B".split())
    state.current_player = 0
    snap = build_decision_snapshot(state, 0, legal_actions=list(dict.fromkeys(game.legal_actions(0))))

    cands = snap.candidates["table"].candidates
    by_tile = {c.action["tile"]: c for c in cands if c.kind == "discard"}
    lead_c = by_tile["7B"]
    safe_c = replace(by_tile["8B"], hand_shape=lead_c.hand_shape)
    rows = [
        {"action_id": lead_c.action_id, "ev_score": 1.00, "ev_fan": 0.0, "shanten_after": 0},
        {"action_id": safe_c.action_id, "ev_score": 0.78, "ev_fan": 0.0, "shanten_after": 0},
    ]
    # Exact endgame enumeration proves 7B deals in with 0.60 prob while 8B has 0.00 deal-in across ALL worlds!
    dealin = [0.0] * 27
    dealin[lead_c.action_id] = 0.60
    dealin[safe_c.action_id] = 0.0
    exp_wall = [0.0] * 27
    exp_wall[parse_tile("9B").index] = 1.0
    fake_endgame = {
        "status": "complete",
        "weighted_dealin_prob": dealin,
        "expected_wall_copies": exp_wall,
    }
    pick, reason = select_discard(rows, [lead_c, safe_c], mode="balanced", endgame=fake_endgame)
    assert pick == safe_c.action_id
    assert reason == "exact_endgame_zero_risk"

    # Also verify recommend() exposes endgame_used in arbitration when complete endgame is passed
    advice = recommend(snap, endgame=fake_endgame)
    assert advice["arbitration"]["endgame_used"] is True
