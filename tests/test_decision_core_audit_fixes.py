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
from decision_strategy.endgame import EnumerationLimits, enumerate_endgame
from decision_core.types import PublicEvent
from assistant.counting import compute_counts
from assistant.winner_inference import infer_winners
from assistant_fixtures import WinRecord as AssistWinRecord, make_state, pong as assist_pong
from engine.game import Game
from engine.hand import Hand
from engine.meld import Meld, MeldKind
from engine.state import GameState, WinRecord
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
    res = enumerate_endgame(public, EnumerationLimits(use_behavioral_likelihood=False))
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


def test_opponent_discard_contexts_track_prior_visibility_suji_and_meld_claim():
    game = Game(seed=211)
    state = game.reset()
    state.phase = "play"
    state.void_suits = [Suit.BING, Suit.WAN, Suit.BING, Suit.TIAO]
    state.event_log = [
        {"seq": 0, "type": "discard", "player": 0, "tile": "3T", "mode": "tedashi"},
        {"seq": 1, "type": "discard", "player": 2, "tile": "6T", "mode": "tedashi"},
        {"seq": 2, "type": "kong", "player": 1, "tile": "6T", "kong_kind": "exposed", "from_player": 2},
    ]
    public = from_engine(state, perspective_player=0).public
    ev = {row.player_id: row for row in analyze_opponent_discard_evidence(public)}
    ctx_6t = ev[2].discard_contexts[0]
    assert ctx_6t.tile == "6T"
    assert ctx_6t.mode == "tedashi"
    assert ctx_6t.prior_visible_count == 0
    assert ctx_6t.suji_partner_visible is True
    assert ctx_6t.claimed_by_meld is True
    assert "discard_claimed_by_meld" in ev[2].evidence


def test_winner_inference_uses_won_player_discard_history():
    # Seat 2 (won) has 3 melds + won on 9W (needs 1 pair of 9W + 1 bamboo run from {2T,3T,4T,5T}).
    # Static unseen pool makes {9W, 2T, 3T, 4T} and {9W, 3T, 4T, 5T} completely symmetric (1:1).
    # Because seat 2 discarded 6T before winning, behavioral likelihood must prefer 234T over 345T!
    state = make_state(
        ["1B", "1B", "2B", "2B", "3B", "3B", "4B", "4B", "5B", "5B", "6B", "6B", "7B"],
        melds={2: [assist_pong("1W"), assist_pong("2W"), assist_pong("3W")]},
        voids={2: "B"},
        won={2: True},
        hidden={2: 4},
        wins=[AssistWinRecord(2, "9W", False, 1)],
        rivers={
            2: ["6T"],
            1: [
                "9W", "9W", "9W",
                "4W", "4W", "4W", "4W", "5W", "5W", "5W", "5W", "6W", "6W", "6W", "6W",
                "7W", "7W", "7W", "7W", "8W", "8W", "8W", "8W",
                "1T", "1T", "1T", "1T", "6T", "6T", "6T",
                "7T", "7T", "7T", "7T", "8T", "8T", "8T", "8T", "9T", "9T", "9T", "9T",
                "2T", "2T", "2T", "3T", "3T", "3T", "4T", "4T", "4T", "5T", "5T", "5T",
            ],
        },
    )
    counts = compute_counts(state)
    (inf,) = infer_winners(state, counts)
    assert inf.complete
    # Expected count of 2T (from 234T) must strictly exceed expected count of 5T (from 345T)
    assert inf.expected[parse_tile("2T").index] > inf.expected[parse_tile("5T").index]


def test_classic_video_2t_5t_9t_across_discard_6t_breaks_symmetry_to_pick_2t():
    """Exact reproduction of the classic Douyin card-counting hand (2T/5T/9T choice).

    - Hero (seat 0, void B): 99W 234W 2T 56789T + pong 1W
    - Seat 1 (right, live, void B, 7 concealed): pong 1T + exposed kong 6T (fed by seat 2!)
      concealed hand is either 234T 55T 99T (World A, waits 5T/9T) or 22T 345T 99T (World B, waits 2T/9T)
    - Seat 2 (across, WON, void B, 4 concealed: 1 pair 8W + 1 bamboo run 234T or 345T, won on 8W):
      previously discarded live 6T (after 3T was visible) into seat 1's exposed kong!
    - Seat 3 (left, WON, void T, 1 concealed 1B, won on 1B)
    - Unseen bamboo tiles = 2T×2, 3T×2, 4T×2, 5T×2, 9T×2 (10 tiles split across seat 1's 7 + seat 2's 3);
      7T & 8T completely exhausted!
    """
    h0 = Hand.from_strings("9W 9W 2W 3W 4W 2T 5T 7T 7T 8T 9T".split())
    h0.add_meld(Meld(MeldKind.PONG, (parse_tile("1W"),) * 3, exposed=True))

    h1 = Hand.from_strings("2T 3T 4T 5T 5T 9T 9T".split())
    h1.add_meld(Meld(MeldKind.PONG, (parse_tile("1T"),) * 3, exposed=True))
    h1.add_meld(Meld(MeldKind.KONG, (parse_tile("6T"),) * 4, exposed=True, from_player=2))

    h2 = Hand.from_strings("2T 3T 4T 8W".split())
    for code in ("5W", "6W", "7W"):
        h2.add_meld(Meld(MeldKind.PONG, (parse_tile(code),) * 3, exposed=True))

    h3 = Hand.from_strings(["1B"])
    for code in ("2B", "3B", "4B", "5B"):
        h3.add_meld(Meld(MeldKind.PONG, (parse_tile(code),) * 3, exposed=True))

    hands = [h0, h1, h2, h3]
    rest = full_wall()
    for hand in hands:
        for t in hand.tiles():
            rest.remove(t)
        for m in hand.melds:
            for t in m.tiles:
                rest.remove(t)
    # Remove the 2 winning tiles (seat 2 won on 8W, seat 3 won on 1B)
    rest.remove(parse_tile("8W"))
    rest.remove(parse_tile("1B"))

    # Empty wall so all remaining tiles are in rivers -> exact 10 unseen bamboo tiles
    state = GameState(
        hands=hands,
        wall=[],
        phase="play",
        current_player=0,
        rivers=[rest, [], [], []],
        void_suits=[Suit.BING, Suit.BING, Suit.BING, Suit.TIAO],
        won=[False, False, True, True],
        win_order=[3, 2],
        win_records=[
            None,
            None,
            WinRecord(tile=parse_tile("8W"), kind="self_draw", from_player=None),
            WinRecord(tile=parse_tile("1B"), kind="self_draw", from_player=None),
        ],
    )
    # Remove all non-target bamboo from wall/hands already done; ensure 3T visible before seat 2 discards live 6T
    state.event_log = [
        {"seq": 0, "type": "discard", "player": 0, "tile": "3T", "mode": "tedashi"},
        {"seq": 1, "type": "discard", "player": 2, "tile": "6T", "mode": "tedashi"},
        {"seq": 2, "type": "kong", "player": 1, "tile": "6T", "kong_kind": "exposed", "from_player": 2},
        {"seq": 3, "type": "self_draw", "player": 3, "tile": "1B"},
        {"seq": 4, "type": "self_draw", "player": 2, "tile": "8W"},
    ]
    legal = [{"kind": "discard", "tile": t} for t in ("2T", "5T", "9T")]
    public = from_engine(state, 0, legal_actions=legal).public

    idx_2t, idx_5t, idx_9t = parse_tile("2T").index, parse_tile("5T").index, parse_tile("9T").index

    # 1. Pure static prior without behavioral likelihood: 9T is 100% lethal, 2T and 5T are 50/50 symmetric!
    static_res = enumerate_endgame(public, EnumerationLimits(use_behavioral_likelihood=False))
    assert static_res["status"] == "complete"
    assert static_res["weighted_dealin_prob"][idx_9t] == pytest.approx(1.0)
    assert static_res["weighted_dealin_prob"][idx_2t] == pytest.approx(0.5, abs=1e-4)
    assert static_res["weighted_dealin_prob"][idx_5t] == pytest.approx(0.5, abs=1e-4)

    # 2. Full Bayesian endgame with behavioral likelihood: seat 2's 6T discard breaks symmetry -> 2T is far safer than 5T!
    full_res = enumerate_endgame(public)
    assert full_res["status"] == "complete"
    assert full_res["weighted_dealin_prob"][idx_9t] == pytest.approx(1.0)
    assert full_res["weighted_dealin_prob"][idx_5t] > 0.65
    assert full_res["weighted_dealin_prob"][idx_2t] < 0.35

    # 3. Strategy arbitration rescues hero from lethal 9T or risky 5T directly to 2T!
    snap = build_decision_snapshot(state, 0, legal_actions=legal)
    cands = snap.candidates["table"].candidates
    by_tile = {c.action["tile"]: c for c in cands}
    c2, c5, c9 = by_tile["2T"], by_tile["5T"], by_tile["9T"]
    same_shape = replace(c2.hand_shape, post_shanten=1, keeps_ting=False)
    c2 = replace(c2, hand_shape=same_shape)
    c5 = replace(c5, hand_shape=same_shape)
    c9 = replace(c9, hand_shape=same_shape)
    rows = [
        {"action_id": c5.action_id, "ev_score": 1.00, "ev_fan": 0.0, "shanten_after": 1},
        {"action_id": c2.action_id, "ev_score": 0.90, "ev_fan": 0.0, "shanten_after": 1},
        {"action_id": c9.action_id, "ev_score": 0.85, "ev_fan": 0.0, "shanten_after": 1},
    ]
    pick, reason = select_discard(rows, [c5, c2, c9], mode="balanced", endgame=full_res)
    assert pick == c2.action_id
    assert reason == "exact_endgame_risk_reduction"


def test_endgame_dynamic_wall_trigger_activates_at_wall_18_with_single_live_opponent():
    # Two opponents have already won (only 1 live opponent left) and wall_count=18 (> 12!).
    # Dynamic trigger widens cap to single_live_wall=24, so exact enumeration runs instead of returning None.
    h0 = Hand.from_strings(["1W", "2W", "3W", "4W", "5W", "6W", "7W"] * 2)
    h1 = Hand.from_strings(["5T"])
    for code in ("1T", "2T", "3T", "4T"):
        h1.add_meld(Meld(MeldKind.PONG, (parse_tile(code),) * 3, exposed=True))
    h2 = Hand.from_strings(["6T"])
    for code in ("1B", "2B", "3B", "4B"):
        h2.add_meld(Meld(MeldKind.PONG, (parse_tile(code),) * 3, exposed=True))
    h3 = Hand.from_strings(["7T"])
    for code in ("5B", "6B", "7B", "8B"):
        h3.add_meld(Meld(MeldKind.PONG, (parse_tile(code),) * 3, exposed=True))
    hands = [h0, h1, h2, h3]
    rest = full_wall()
    for hand in hands:
        for t in hand.tiles():
            rest.remove(t)
        for m in hand.melds:
            for t in m.tiles:
                rest.remove(t)
    rest.remove(parse_tile("6T"))
    rest.remove(parse_tile("7T"))
    # Keep 18 void-for-live-opp tiles in wall (all WAN + BING) so wall_count == 18 > 12
    wall = [t for t in rest if t.suit is not Suit.TIAO][:18]
    for t in wall:
        rest.remove(t)
    state = GameState(
        hands=hands,
        wall=wall,
        phase="play",
        current_player=0,
        rivers=[rest[i::4] for i in range(4)],
        void_suits=[Suit.BING, Suit.WAN, Suit.WAN, Suit.WAN],
        won=[False, False, True, True],
        win_order=[2, 3],
        win_records=[
            None,
            None,
            WinRecord(tile=parse_tile("6T"), kind="self_draw", from_player=None),
            WinRecord(tile=parse_tile("7T"), kind="self_draw", from_player=None),
        ],
    )
    public = from_engine(state, 0, legal_actions=[{"kind": "discard", "tile": "1W"}]).public
    assert public.wall_count.value == 18
    res = enumerate_endgame(public)
    assert res is not None and res["status"] == "complete"


def test_exact_discard_ron_cost_matches_engine_calculate_fan():
    """P19-A equivalence test: fast exact endgame payout must match engine.fan_calc bit-for-bit."""
    import numpy as np
    from decision_strategy.endgame import _exact_discard_ron_cost
    from engine.config import RuleConfig
    from engine.fan_calc import WinContext, calculate_fan

    cases = [
        # (concealed_13_or_less, melds_spec, extra, after_kong, haidi)
        ("1W 2W 3W 4W 5W 6W 7W 8W 9W 2T 3T 4T 5T", [], "5T", False, False),  # ping_hu
        ("1W 1W 1W 2W 2W 2W 3W 3W 3W 4W 4W 5W 5W", [], "5W", False, False),  # pure_suit + all_pongs
        ("1W 1W 2W 2W 3W 3W 4W 4W 5T 5T 6T 6T 7T", [], "7T", False, False),  # seven_pairs
        ("1W 1W 2W 2W 2W 2W 3W 3W 4W 4W 5W 5W 6W", [], "6W", True, False),   # pure_suit + seven_pairs + root + after_kong
        ("5T", [("pong", "1T"), ("pong", "2T"), ("pong", "3T"), ("kong", "4T")], "5T", False, True),  # jin_gou_diao + pure_suit + root + haidi
        ("1W 1W 2T 2T", [("pong", "3T"), ("kong", "9W"), ("pong", "5W")], "1W", False, False),  # all_pongs + root
    ]
    cfg = RuleConfig(base_score=1, max_fan=5)
    for tiles_s, melds_spec, extra_s, after_kong, haidi in cases:
        extra_t = parse_tile(extra_s)
        h_win = Hand.from_strings(tiles_s.split())
        h_win.add(extra_t)
        meld_suit_mask = 0
        meld_tile_counts = [0] * 27
        for kind_s, code in melds_spec:
            t = parse_tile(code)
            if kind_s == "pong":
                h_win.add_meld(Meld(MeldKind.PONG, (t,) * 3, exposed=True))
                meld_tile_counts[t.index] += 3
            else:
                h_win.add_meld(Meld(MeldKind.KONG, (t,) * 4, exposed=True))
                meld_tile_counts[t.index] += 4
            meld_suit_mask |= 1 << (t.index // 9)

        expected = float(calculate_fan(h_win, WinContext(after_kong=after_kong, haidi=haidi), cfg).score_per_payer)
        h_pre = Hand.from_strings(tiles_s.split())
        got = _exact_discard_ron_cost(
            np.asarray(h_pre.counts, dtype=np.uint8),
            extra_t.index,
            meld_count=len(melds_spec),
            meld_suit_mask=meld_suit_mask,
            meld_tile_counts=tuple(meld_tile_counts),
            context_fan=int(after_kong) + int(haidi),
            config=cfg,
        )
        assert got == expected, f"Mismatch for {tiles_s} + {extra_s}: {got} != {expected}"


def test_endgame_expected_dealin_cost_distinguishes_pure_suit_from_ping_hu():
    """P19-A (Lao Hu p19 07:19 motif): when two discards have EQUAL 100% deal-in probability,
    one into a pure-suit giant hand (2T -> seat 2 pure TIAO, 4 pts) and one into a mixed ping-hu
    small hand (2W -> seat 1 mixed W+T, 1 pt), expected_dealin_cost strictly ranks 2T >> 2W."""
    # Hero holds 2W and 2T among 14 tiles.
    h0 = Hand.from_strings(["2W", "2T", "4W", "5W", "6W", "7W", "7W", "8W", "8W", "9W", "9W", "4T", "4T", "4T"])
    # Seat 1 (mixed, void B): 3 melds (3W, 6W, 8T) + concealed [1W, 3W? -> use 1W, 3W unavailable if 3W ponged -> use 1W, 3W? 3W has 4th copy!]
    # Better: Seat 1 melds = (4W? used), use (7W? used), keep clean distinct ranks:
    # Seat 1 melds: (6W, 8T, 9T? no 9T for seat 2) -> (6B? void B -> W/T only: 6W, 8W? used -> put BING in h0!)
    h0 = Hand.from_strings(["2W", "2T", "4B", "5B", "6B", "7B", "7B", "8B", "8B", "9B", "9B", "4T", "4T", "4T"])
    # Seat 1 (mixed W+T, void B): 3 melds (5W, 6W, 8T) + concealed [1W, 3W, 7W, 7W] -> kanchan wait on 2W (ping_hu = 0 fan = 1 pt!)
    h1 = Hand.from_strings(["1W", "3W", "7W", "7W"])
    for code in ("5W", "6W", "8T"):
        h1.add_meld(Meld(MeldKind.PONG, (parse_tile(code),) * 3, exposed=True))
    # Seat 2 (PURE TIAO, void W): 3 TIAO melds (5T, 6T, 7T) + concealed [1T, 3T, 9T, 9T] -> kanchan wait on 2T (pure_suit = 2 fan = 4 pts!)
    h2 = Hand.from_strings(["1T", "3T", "9T", "9T"])
    for code in ("5T", "6T", "7T"):
        h2.add_meld(Meld(MeldKind.PONG, (parse_tile(code),) * 3, exposed=True))
    # Seat 3 already won
    h3 = Hand.from_strings(["6B"])
    for code in ("1B", "2B", "3B", "5B"):
        h3.add_meld(Meld(MeldKind.PONG, (parse_tile(code),) * 3, exposed=True))

    hands = [h0, h1, h2, h3]
    rest = full_wall()
    for hand in hands:
        for t in hand.tiles():
            rest.remove(t)
        for m in hand.melds:
            for t in m.tiles:
                rest.remove(t)
    rest.remove(parse_tile("6B"))  # seat 3's winning tile
    # Wall has 2 BING tiles (void for seat 1, and seat 2 is void W; keep 1B/2B? already used -> 4B/7B/8B/9B remaining in rest)
    # Use 2 WAN tiles? No, WAN is void for seat 2, so put 2 BING tiles that can't enter seat 1 (void B) and can't form a 2-tile meld for seat 2.
    wall = [parse_tile("4B"), parse_tile("7B")]
    for t in wall:
        rest.remove(t)

    state = GameState(
        hands=hands,
        wall=wall,
        phase="play",
        current_player=0,
        rivers=[rest[i::4] for i in range(4)],
        void_suits=[Suit.BING, Suit.BING, Suit.WAN, Suit.WAN],
        won=[False, False, False, True],
        win_order=[3],
        win_records=[None, None, None, WinRecord(tile=parse_tile("6B"), kind="self_draw", from_player=None)],
    )
    public = from_engine(state, 0, legal_actions=[{"kind": "discard", "tile": "2W"}, {"kind": "discard", "tile": "2T"}]).public
    res = enumerate_endgame(public, EnumerationLimits(use_behavioral_likelihood=False))
    assert res is not None and res["status"] == "complete"

    idx_2w, idx_2t = parse_tile("2W").index, parse_tile("2T").index
    # Both 2W and 2T have identical 100% deal-in probability!
    assert res["weighted_dealin_prob"][idx_2w] == pytest.approx(1.0)
    assert res["weighted_dealin_prob"][idx_2t] == pytest.approx(1.0)
    # Yet 2T deals into Seat 2's pure-TIAO (4 pts) while 2W deals into Seat 1's ping-hu (1 pt)!
    assert res["expected_dealin_cost"][idx_2t] == pytest.approx(4.0)
    assert res["expected_dealin_cost"][idx_2w] == pytest.approx(1.0)
    assert res["expected_dealin_cost_by_seat"]["2"][idx_2t] == pytest.approx(4.0)
    assert res["expected_dealin_cost_by_seat"]["1"][idx_2w] == pytest.approx(1.0)


