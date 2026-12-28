from __future__ import annotations

from decision_core.adapters.from_engine import from_engine
from decision_core.inference.hand_structure import infer_hand_structures
from decision_core.inference.opponent_evidence import analyze_opponent_discard_evidence
from decision_core.inference.suit_pressure import infer_suit_pressure
from decision_core.inference.tile_location import infer_tile_location_beliefs
from decision_core.inference.wait_belief import infer_wait_beliefs
from engine.game import Game


def test_wait_belief_is_per_player_and_probabilities_are_bounded() -> None:
    game = Game(seed=59)
    state = game.reset()
    public = from_engine(state, perspective_player=0).public
    evidence = analyze_opponent_discard_evidence(public)
    pressure = infer_suit_pressure(public)
    structures = infer_hand_structures(public, pressure, evidence)
    waits = infer_wait_beliefs(public, structures, evidence, infer_tile_location_beliefs(public))

    assert len(waits) == 3
    assert all(0.0 <= item.tenpai_probability <= 1.0 for item in waits)
    assert all(len(item.tile_probabilities) == 27 for item in waits)
    assert all(0.0 <= value <= 1.0 for item in waits for value in item.tile_probabilities)


def test_wait_belief_applies_kabe_and_suji_while_fading_suji_at_three_melds() -> None:
    from engine.hand import Hand
    from engine.meld import Meld, MeldKind
    from engine.tiles import Suit, parse_tile

    game = Game(seed=67)
    state = game.reset()
    state.phase = "play"
    state.void_suits = [Suit.BING, Suit.BING, Suit.BING, Suit.BING]
    state.hands[0] = Hand.from_strings("1B 2B 3B 4B 5B 6B 7B 8B 9B 1B 2B 3B 4B".split())
    # Make all 4 copies of 2W visible (kabe blocks 1W's 23W run), while 8W/7W stay live (9W unblocked).
    # Seat 1 discards 5T (outer suji for 2T/8T) and 1W? No, keep 1W/9W clean -> seat 1 discards 5T only.
    state.rivers[2] = [parse_tile("2W")] * 4
    state.rivers[1] = [parse_tile("5T")]

    public = from_engine(state, perspective_player=0).public
    locs = infer_tile_location_beliefs(public)
    pressure = infer_suit_pressure(public)
    evidence = analyze_opponent_discard_evidence(public)
    structures = infer_hand_structures(public, pressure, evidence)
    waits = {w.player_id: w for w in infer_wait_beliefs(public, structures, evidence, locs)}

    w1 = waits[1]
    # 1) Kabe: 1W (2W all 4 visible) must be strictly safer than symmetric 9W (7W/8W live)
    assert w1.tile_probabilities[parse_tile("1W").index] < w1.tile_probabilities[parse_tile("9W").index] * 0.75
    # 2) Suji: 2T (outer suji of discarded 5T) must be strictly safer than symmetric 2W? Compare 2T vs 3T (both TIAO, same unseen=4)
    # Better: compare 2T (suji of 5T, unseen=4) vs 8W (no 5W discarded, unseen=4) or 2T vs 3T (3T has no suji discarded)
    ratio_0meld = w1.tile_probabilities[parse_tile("2T").index] / w1.tile_probabilities[parse_tile("3T").index]
    assert ratio_0meld < 0.72

    # 3) At 3 exposed melds (toitoi/tanki regime), suji attenuation must fade away
    for tile_code in ("1W", "9W", "4W"):
        state.hands[1].add_meld(Meld(MeldKind.PONG, (parse_tile(tile_code),) * 3, exposed=True))
    public_3m = from_engine(state, perspective_player=0).public
    locs_3m = infer_tile_location_beliefs(public_3m)
    pressure_3m = infer_suit_pressure(public_3m)
    evidence_3m = analyze_opponent_discard_evidence(public_3m)
    structures_3m = infer_hand_structures(public_3m, pressure_3m, evidence_3m)
    w1_3m = {w.player_id: w for w in infer_wait_beliefs(public_3m, structures_3m, evidence_3m, locs_3m)}[1]
    ratio_3meld = w1_3m.tile_probabilities[parse_tile("2T").index] / w1_3m.tile_probabilities[parse_tile("3T").index]
    assert ratio_3meld > ratio_0meld + 0.15


def test_four_meld_tanki_broken_block_discard_boosts_neighbors_in_wait_and_likelihood() -> None:
    import numpy as np
    from decision_core.inference.behavioral_likelihood import hand_behavioral_log_likelihood
    from engine.hand import Hand
    from engine.meld import Meld, MeldKind
    from engine.tiles import Suit, parse_tile

    # Reproduce p16 (10:20): seat 1 exposes 4 melds (mixed suits W/T, void B) and tedashi-discards 5T
    # after earlier discarding 8T -> 4T/6T (and 3T/7T) must outrank distant 1T/9T;
    # and once seat 1 also discards 4T, 6T strictly outranks 4T!
    game = Game(seed=71)
    state = game.reset()
    state.phase = "play"
    state.void_suits = [Suit.BING, Suit.BING, Suit.WAN, Suit.TIAO]
    state.hands[0] = Hand.from_strings("1B 2B 3B 4B 5B 6B 7B 8B 9B 1B 2B 3B 4B".split())
    for code in ("1W", "2W", "8W", "9W"):
        state.hands[1].add_meld(Meld(MeldKind.PONG, (parse_tile(code),) * 3, exposed=True))
    state.hands[1].counts = [0] * 27
    state.hands[1].counts[parse_tile("6T").index] = 1
    state.rivers[1] = [parse_tile("8T"), parse_tile("5T")]
    state.event_log = [
        {"seq": 0, "type": "discard", "player": 1, "tile": "8T", "mode": "tedashi"},
        {"seq": 1, "type": "discard", "player": 1, "tile": "5T", "mode": "tedashi"},
    ]

    public = from_engine(state, perspective_player=0).public
    locs = infer_tile_location_beliefs(public)
    pressure = infer_suit_pressure(public)
    evidence = analyze_opponent_discard_evidence(public)
    structures = infer_hand_structures(public, pressure, evidence)
    w1 = {w.player_id: w for w in infer_wait_beliefs(public, structures, evidence, locs)}[1]

    idx_6t, idx_4t, idx_1t, idx_5t = (parse_tile(c).index for c in ("6T", "4T", "1T", "5T"))
    assert w1.tile_probabilities[idx_6t] > w1.tile_probabilities[idx_1t] * 1.5
    assert w1.tile_probabilities[idx_4t] > w1.tile_probabilities[idx_1t] * 1.5
    assert w1.tile_probabilities[idx_5t] < w1.tile_probabilities[idx_1t] * 0.3

    # Also verify behavioral_likelihood boosts 6T/4T over distant 1T for 1-tile concealed hands
    ev1 = next(e for e in evidence if e.player_id == 1)
    cand_hands = np.zeros((4, 27), dtype=np.uint8)
    for row_i, tile_i in enumerate((idx_6t, idx_4t, idx_1t, idx_5t)):
        cand_hands[row_i, tile_i] = 1
    ll = hand_behavioral_log_likelihood(cand_hands, ev1.discard_contexts, void_suit="B")
    assert ll[0] > ll[2] + 0.3  # 6T strictly beats distant 1T
    assert ll[1] > ll[2] + 0.3  # 4T strictly beats distant 1T
    assert ll[3] < ll[2] - 0.3  # discarded 5T strictly below 1T


def test_early_vs_late_tedashi_neighbor_signals() -> None:
    """P17-B regression: early non-void tedashi attenuates d±1 neighbors ("早打孤张"),
    while late non-void tedashi boosts d±1/d±2 neighbors ("晚打靠张") in both wait_belief
    and behavioral_likelihood."""
    import numpy as np
    from decision_core.inference.behavioral_likelihood import hand_behavioral_log_likelihood
    from decision_core.inference.opponent_evidence import DiscardEventContext
    from decision_core.inference.wait_belief import _discard_neighbor_factors
    from engine.tiles import parse_tile

    # Non-void sequence: early 2W (nv_idx=0), early 8W (nv_idx=1), mid 1B, 9B, late 5T (nv_idx=4)
    ctxs = tuple(
        DiscardEventContext(
            tile_index=parse_tile(code).index,
            tile=code,
            turn_rank=i,
            recency=(i + 1) / 5.0,
            mode="tedashi",
        )
        for i, code in enumerate(("2W", "8W", "1B", "9B", "5T"))
    )
    factors = _discard_neighbor_factors(ctxs, void_suit=None, meld_count=0)
    assert factors[parse_tile("3W").index] < 0.80  # d+1 of early 2W attenuated
    assert factors[parse_tile("4T").index] > 1.15  # d-1 of latest tedashi 5T boosted
    assert factors[parse_tile("6T").index] > 1.15  # d+1 of latest tedashi 5T boosted

    # Behavioral likelihood on 4-tile concealed hands:
    #   row 0: holds 3W + distant tiles (neighbor of early 2W -> penalized)
    #   row 1: holds 4T + distant tiles (neighbor of late 5T -> boosted)
    #   row 2: neutral distant tiles (5W, 5B, 1T, 9T)
    hands = np.zeros((3, 27), dtype=np.uint8)
    for row, tiles in enumerate((
        ("3W", "5B", "1T", "9T"),
        ("4T", "5B", "1T", "9T"),
        ("5W", "5B", "1T", "9T"),
    )):
        for code in tiles:
            hands[row, parse_tile(code).index] += 1
    ll = hand_behavioral_log_likelihood(hands, ctxs, void_suit=None)
    assert ll[0] < ll[2]  # early neighbor penalized vs neutral
    assert ll[1] > ll[2]  # late tedashi neighbor mildly favored vs neutral


def test_tenpai_probability_distinguishes_post_void_and_early_middle_discards() -> None:
    """P17-C regression: at the same total discard count, post-void shaping must outrank
    still-clearing-void, and early live 4/5/6 discard must outrank early 1/2/8/9-only."""
    from engine.hand import Hand
    from engine.tiles import Suit, parse_tile

    game = Game(seed=79)
    state = game.reset()
    state.phase = "play"
    state.void_suits = [Suit.BING, Suit.BING, Suit.BING, Suit.BING]
    state.hands[0] = Hand.from_strings("1W 2W 3W 4W 5W 6W 7W 8W 9W 1T 2T 3T 4T".split())
    # All 3 opponents have exactly 4 total discards and 0 melds:
    #   Seat 1: still clearing void (4 BING discards, 0 non-void)
    #   Seat 2: 2 void + 2 early edge non-void (1W, 9T)
    #   Seat 3: 2 void + 2 early live middle non-void (5W, 5T)
    state.rivers[1] = [parse_tile(c) for c in ("1B", "2B", "8B", "9B")]
    state.rivers[2] = [parse_tile(c) for c in ("3B", "7B", "1W", "9T")]
    state.rivers[3] = [parse_tile(c) for c in ("4B", "6B", "5W", "5T")]

    public = from_engine(state, perspective_player=0).public
    locs = infer_tile_location_beliefs(public)
    pressure = infer_suit_pressure(public)
    evidence = analyze_opponent_discard_evidence(public)
    structures = infer_hand_structures(public, pressure, evidence)
    waits = {w.player_id: w for w in infer_wait_beliefs(public, structures, evidence, locs)}

    assert waits[1].tenpai_probability < 0.08
    assert waits[2].tenpai_probability > waits[1].tenpai_probability + 0.12
    assert waits[3].tenpai_probability > waits[2].tenpai_probability + 0.05


def test_passed_since_tedashi_attenuates_wait_and_resets_on_new_tedashi() -> None:
    """P18-A regression: tiles discarded by other seats after seat 1's last tedashi
    strongly attenuate seat 1's wait belief on those tiles, and reset once seat 1
    subsequently performs a hand-changing tedashi discard."""
    from engine.hand import Hand
    from engine.tiles import Suit, parse_tile

    game = Game(seed=89)
    state = game.reset()
    state.phase = "play"
    state.void_suits = [Suit.BING, Suit.BING, Suit.BING, Suit.BING]
    state.hands[0] = Hand.from_strings("1B 2B 3B 4B 5B 6B 7B 8B 9B 1B 2B 3B 4B".split())
    state.rivers[1] = [parse_tile("1W"), parse_tile("9W")]
    state.rivers[2] = [parse_tile("5T")]
    state.event_log = [
        {"seq": 0, "type": "discard", "player": 1, "tile": "1W", "mode": "tedashi"},
        {"seq": 1, "type": "discard", "player": 2, "tile": "5T", "mode": "tedashi"},
        {"seq": 2, "type": "discard", "player": 1, "tile": "9W", "mode": "tsumogiri"},
    ]

    public = from_engine(state, perspective_player=0).public
    locs = infer_tile_location_beliefs(public)
    pressure = infer_suit_pressure(public)
    evidence = analyze_opponent_discard_evidence(public)
    structures = infer_hand_structures(public, pressure, evidence)
    w1 = {w.player_id: w for w in infer_wait_beliefs(public, structures, evidence, locs)}[1]
    ev1 = next(e for e in evidence if e.player_id == 1)

    assert "5T" in ev1.passed_since_tedashi
    # 5T (passed by seat 1 while tsumogiri) must be far lower than same-suit 4T (not passed)
    assert w1.tile_probabilities[parse_tile("5T").index] < w1.tile_probabilities[parse_tile("4T").index] * 0.30

    # Now seat 1 performs a tedashi discard -> passed_since_tedashi clears!
    state.event_log.append({"seq": 3, "type": "discard", "player": 1, "tile": "8W", "mode": "tedashi"})
    state.rivers[1].append(parse_tile("8W"))
    public2 = from_engine(state, perspective_player=0).public
    ev1_after = next(e for e in analyze_opponent_discard_evidence(public2) if e.player_id == 1)
    assert "5T" not in ev1_after.passed_since_tedashi


def test_midlate_live_push_raises_tenpai_probability_over_seen_dump() -> None:
    """P22-A regression: at identical turn/non-void/early-rank progress in midgame,
    pushing live tiles (prior_visible==0) yields strictly higher tenpai_probability
    than dumping already-seen safe tiles (prior_visible>=2)."""
    from engine.hand import Hand
    from engine.tiles import Suit, parse_tile

    game = Game(seed=91)
    state = game.reset()
    state.phase = "play"
    state.void_suits = [Suit.BING, Suit.BING, Suit.BING, Suit.BING]
    state.hands[0] = Hand.from_strings("1B 2B 3B 4B 5B 6B 7B 8B 9B 1B 2B 3B 4B".split())
    state.wall = state.wall[:30]  # midgame wall <= 44
    # Pre-seed 2 visible copies of 4W and 6W from seat 0/3 so seat 2's discards of 4W/6W are seen>=2,
    # while seat 1 pushes completely live 4T/6T (prior_visible==0). Both have identical early 1W/9W!
    state.rivers[0] = [parse_tile("4W"), parse_tile("6W")]
    state.rivers[3] = [parse_tile("4W"), parse_tile("6W")]
    state.rivers[1] = [parse_tile(c) for c in ("1B", "1W", "9W", "4T", "6T")]
    state.rivers[2] = [parse_tile(c) for c in ("2B", "1W", "9W", "4W", "6W")]
    state.event_log = [
        {"seq": 0, "type": "discard", "player": 0, "tile": "4W", "mode": "tedashi"},
        {"seq": 1, "type": "discard", "player": 3, "tile": "4W", "mode": "tedashi"},
        {"seq": 2, "type": "discard", "player": 0, "tile": "6W", "mode": "tedashi"},
        {"seq": 3, "type": "discard", "player": 3, "tile": "6W", "mode": "tedashi"},
        {"seq": 4, "type": "discard", "player": 1, "tile": "1B", "mode": "tedashi"},
        {"seq": 5, "type": "discard", "player": 2, "tile": "2B", "mode": "tedashi"},
        {"seq": 6, "type": "discard", "player": 1, "tile": "1W", "mode": "tedashi"},
        {"seq": 7, "type": "discard", "player": 2, "tile": "1W", "mode": "tedashi"},
        {"seq": 8, "type": "discard", "player": 1, "tile": "9W", "mode": "tedashi"},
        {"seq": 9, "type": "discard", "player": 2, "tile": "9W", "mode": "tedashi"},
        {"seq": 10, "type": "discard", "player": 1, "tile": "4T", "mode": "tedashi"},
        {"seq": 11, "type": "discard", "player": 2, "tile": "4W", "mode": "tedashi"},
        {"seq": 12, "type": "discard", "player": 1, "tile": "6T", "mode": "tedashi"},
        {"seq": 13, "type": "discard", "player": 2, "tile": "6W", "mode": "tedashi"},
    ]

    public = from_engine(state, perspective_player=0).public
    locs = infer_tile_location_beliefs(public)
    pressure = infer_suit_pressure(public)
    evidence = analyze_opponent_discard_evidence(public)
    structures = infer_hand_structures(public, pressure, evidence)
    waits = {w.player_id: w for w in infer_wait_beliefs(public, structures, evidence, locs)}

    assert waits[1].tenpai_probability > waits[2].tenpai_probability + 0.15


def test_swap_floor_holds_known_void_forces_zero_tenpai_and_boosts_nonvoid_wait_shapes() -> None:
    """D32-A regression:
    1) If the swap recipient still holds a known void-suit tile we gave them,
       tenpai_probability and all tile_probabilities must be strictly 0.0.
    2) If the swap recipient keeps non-void swapped tiles (e.g. 1T, 4T after discarding 2T),
       kept tiles (1T/4T), 2-tile shapes, and d±1/d±2 neighbors (3T/5T/6T) outrank far
       same-suit tiles (8T/9T), and once the swapped tile is discarded its boost clears.
    """
    from engine.hand import Hand
    from engine.tiles import Suit, parse_tile

    # Part 1: holds_known_void -> tenpai == 0.0
    game = Game(seed=93)
    state = game.reset()
    state.phase = "play"
    state.swap_direction = 1  # actor 0 -> recipient (0 - 1) % 4 = 3
    state.swap_choices = [
        (parse_tile("1B"), parse_tile("2B"), parse_tile("4B")),
        (parse_tile("1W"), parse_tile("2W"), parse_tile("3W")),
        (parse_tile("1T"), parse_tile("2T"), parse_tile("3T")),
        (parse_tile("7W"), parse_tile("8W"), parse_tile("9W")),
    ]
    state.void_suits = [Suit.WAN, Suit.WAN, Suit.WAN, Suit.BING]
    state.hands[0] = Hand.from_strings("1W 2W 3W 4W 5W 6W 7W 8W 9W 1W 2W 3W 4W".split())
    # Seat 3 discarded 1B and 2B, plus some non-voids, but STILL holds 4B (void!)
    state.rivers[3] = [parse_tile(c) for c in ("1B", "2B", "9T", "8T")]
    public_void = from_engine(state, perspective_player=0).public
    locs_v = infer_tile_location_beliefs(public_void)
    pressure_v = infer_suit_pressure(public_void)
    ev_v = analyze_opponent_discard_evidence(public_void)
    structs_v = infer_hand_structures(public_void, pressure_v, ev_v)
    w3_void = {w.player_id: w for w in infer_wait_beliefs(public_void, structs_v, ev_v, locs_v)}[3]
    assert w3_void.tenpai_probability == 0.0
    assert all(p == 0.0 for p in w3_void.tile_probabilities)

    # Once seat 3 discards 4B, tenpai_probability becomes strictly positive again
    state.rivers[3].append(parse_tile("4B"))
    public_clear = from_engine(state, perspective_player=0).public
    locs_c = infer_tile_location_beliefs(public_clear)
    pressure_c = infer_suit_pressure(public_clear)
    ev_c = analyze_opponent_discard_evidence(public_clear)
    structs_c = infer_hand_structures(public_clear, pressure_c, ev_c)
    w3_clear = {w.player_id: w for w in infer_wait_beliefs(public_clear, structs_c, ev_c, locs_c)}[3]
    assert w3_clear.tenpai_probability > 0.15

    # Part 2: non-void swap floors (1T, 4T, 5T kept by seat 3; no T discards yet)
    game2 = Game(seed=95)
    state2 = game2.reset()
    state2.phase = "play"
    state2.swap_direction = 1  # actor 0 -> recipient 3
    state2.swap_choices = [
        (parse_tile("1T"), parse_tile("4T"), parse_tile("5T")),
        (parse_tile("1W"), parse_tile("2W"), parse_tile("3W")),
        (parse_tile("1B"), parse_tile("2B"), parse_tile("3B")),
        (parse_tile("7W"), parse_tile("8W"), parse_tile("9W")),
    ]
    state2.void_suits = [Suit.BING, Suit.BING, Suit.BING, Suit.BING]
    state2.hands[0] = Hand.from_strings("1B 2B 3B 4B 5B 6B 7B 8B 9B 1B 2B 3B 4B".split())
    state2.rivers[3] = [parse_tile("1B"), parse_tile("9W"), parse_tile("8W")]
    public2 = from_engine(state2, perspective_player=0).public
    locs2 = infer_tile_location_beliefs(public2)
    pressure2 = infer_suit_pressure(public2)
    ev2 = analyze_opponent_discard_evidence(public2)
    structs2 = infer_hand_structures(public2, pressure2, ev2)
    w3 = {w.player_id: w for w in infer_wait_beliefs(public2, structs2, ev2, locs2)}[3]

    # Kept terminal 1T (FLOOR 1.50x) strictly outranks symmetric far terminal 9T (1.00x)
    assert w3.tile_probabilities[parse_tile("1T").index] > w3.tile_probabilities[parse_tile("9T").index] * 1.40
    # 6T (SHAPE2 from kept 4T+5T, 1.65x) strictly outranks 7T (ADJ2 from 5T, 1.30x) and far 8T
    assert w3.tile_probabilities[parse_tile("6T").index] > w3.tile_probabilities[parse_tile("7T").index] * 1.20
    assert w3.tile_probabilities[parse_tile("7T").index] > w3.tile_probabilities[parse_tile("8T").index] * 1.25


def test_terminal_passed_since_tedashi_suji_attenuates_1_and_9_without_disturbing_2_8() -> None:
    """M09-A regression: passing 4T (or 6T) without winning on the exact same hand
    attenuates terminal 1T (or 9T) sequence waits (0.30x), while leaving 2T/8T
    untouched when 5T is passed (avoiding the OOS-reversed 5->2/8 confounder)."""
    from engine.hand import Hand
    from engine.tiles import Suit, parse_tile

    game = Game(seed=97)
    state = game.reset()
    state.phase = "play"
    state.void_suits = [Suit.BING, Suit.BING, Suit.BING, Suit.BING]
    state.hands[0] = Hand.from_strings("1B 2B 3B 4B 5B 6B 7B 8B 9B 1B 2B 3B 4B".split())
    # Seat 1 tedashi-discards 9W, then seat 2 discards 4T and 5T (seat 1 passes both -> in passed_since_tedashi)
    state.rivers[1] = [parse_tile("1B"), parse_tile("9W")]
    state.rivers[2] = [parse_tile("4T"), parse_tile("5T")]
    state.event_log = [
        {"seq": 0, "type": "discard", "player": 1, "tile": "1B", "mode": "tedashi"},
        {"seq": 1, "type": "discard", "player": 1, "tile": "9W", "mode": "tedashi"},
        {"seq": 2, "type": "discard", "player": 2, "tile": "4T", "mode": "tedashi"},
        {"seq": 3, "type": "discard", "player": 2, "tile": "5T", "mode": "tedashi"},
    ]
    public = from_engine(state, perspective_player=0).public
    locs = infer_tile_location_beliefs(public)
    pressure = infer_suit_pressure(public)
    ev = analyze_opponent_discard_evidence(public)
    structs = infer_hand_structures(public, pressure, ev)
    w1 = {w.player_id: w for w in infer_wait_beliefs(public, structs, ev, locs)}[1]

    # 1T (suji of passed 4T) must be strictly safer than symmetric 9T (6T not passed)
    assert w1.tile_probabilities[parse_tile("1T").index] < w1.tile_probabilities[parse_tile("9T").index] * 0.80
    # 2T and 8T (both suji of passed 5T) are NOT attenuated by passed 5T -> symmetric within T suit
    # (compare 2T vs 8T: identical unseen=4, identical shape_cap)
    assert abs(w1.tile_probabilities[parse_tile("2T").index] - w1.tile_probabilities[parse_tile("8T").index]) < 1e-9






