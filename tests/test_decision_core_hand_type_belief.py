from __future__ import annotations

from decision_core.adapters.from_engine import from_engine
from decision_core.inference.hand_structure import infer_hand_structures
from decision_core.inference.hand_type_belief import infer_hand_type_beliefs
from decision_core.inference.opponent_evidence import analyze_opponent_discard_evidence
from decision_core.inference.suit_pressure import infer_suit_pressure
from decision_core.inference.tile_location import infer_tile_location_beliefs
from decision_core.inference.wait_belief import infer_wait_beliefs
from engine.game import Game


def test_hand_type_belief_keeps_big_hand_types_separate() -> None:
    game = Game(seed=61)
    state = game.reset()
    public = from_engine(state, perspective_player=0).public
    evidence = analyze_opponent_discard_evidence(public)
    pressure = infer_suit_pressure(public)
    structures = infer_hand_structures(public, pressure, evidence)
    waits = infer_wait_beliefs(public, structures, evidence, infer_tile_location_beliefs(public))
    types = infer_hand_type_beliefs(public, structures, waits, pressure)

    assert len(types) == 3
    assert all(len(item.pure_suit) == 3 for item in types)
    assert all(0.0 <= item.seven_pairs <= 1.0 for item in types)
    assert all(0.0 <= item.completion_before_wall_probability <= 1.0 for item in types)


def test_seven_pairs_belief_rises_for_zero_meld_middle_discards() -> None:
    """P17-D regression: 0-meld seven-pairs belief must rise (not fall) with non-void
    progress and middle-tile 4/5/6 releases, while staying 0 when melds exist."""
    from engine.hand import Hand
    from engine.meld import Meld, MeldKind
    from engine.tiles import Suit, parse_tile

    game = Game(seed=83)
    state = game.reset()
    state.phase = "play"
    state.void_suits = [Suit.BING, Suit.BING, Suit.BING, Suit.BING]
    state.hands[0] = Hand.from_strings("1W 2W 3W 4W 5W 6W 7W 8W 9W 1T 2T 3T 4T".split())
    # Seat 1: opening (0 discards, 0 melds) -> very low seven-pairs prior
    state.rivers[1] = []
    # Seat 2: 0 melds, cleared void + cut 4 non-void tiles including early middle 5W/6T/4W
    state.rivers[2] = [parse_tile(c) for c in ("1B", "2B", "5W", "6T", "4W", "5T")]
    # Seat 3: same river as seat 2, but exposed a pong -> seven_pairs MUST be 0.0
    state.rivers[3] = [parse_tile(c) for c in ("3B", "7B", "5W", "6T", "4W", "5T")]
    state.hands[3].add_meld(Meld(MeldKind.PONG, (parse_tile("1W"),) * 3, exposed=True))

    public = from_engine(state, perspective_player=0).public
    evidence = analyze_opponent_discard_evidence(public)
    pressure = infer_suit_pressure(public)
    structures = infer_hand_structures(public, pressure, evidence)
    waits = infer_wait_beliefs(public, structures, evidence, infer_tile_location_beliefs(public))
    by_id = {h.player_id: h for h in infer_hand_type_beliefs(public, structures, waits, pressure)}
    struct_by = {s.player_id: s for s in structures}

    assert by_id[1].seven_pairs < 0.05
    assert by_id[2].seven_pairs > 0.35
    assert by_id[2].seven_pairs > by_id[1].seven_pairs * 8.0
    assert "seven_pairs_candidate" in struct_by[2].structure_paths
    assert "seven_pairs_candidate" not in struct_by[1].structure_paths
    assert by_id[3].seven_pairs == 0.0


def test_pure_suit_pool_feasibility_and_swap_floor_conservation() -> None:
    """Real-time pure-suit belief must respect other seats' swap floors and penalize
    tight/broken pools that cannot form valid pure-suit melds/tenpai."""
    from decision_core.inference.hand_type_belief import (
        _can_complete_pure_win,
        _min_pure_suit_shanten,
        _pure_suit_pool_feasibility,
    )
    from engine.hand import Hand
    from engine.meld import Meld, MeldKind
    from engine.tiles import Suit, parse_tile

    # Direct combinatorial check on Hand 3 Step 210 Seat 3 avail=[2,1,0,3,0,1,2,0,1], concealed=10:
    # 0 slack, 3 dead-isolated tiles (2B, 6B, 9B), 0 pure tenpai hands, 0 live winning completions.
    broken_avail = (2, 1, 0, 3, 0, 1, 2, 0, 1)
    assert _min_pure_suit_shanten(broken_avail, 10) >= 1
    assert not _can_complete_pure_win(broken_avail, 10)
    assert _pure_suit_pool_feasibility(broken_avail, 10) < 0.05
    # Shortage by even 1 tile -> strictly 0.0
    assert _pure_suit_pool_feasibility((1, 1, 0, 3, 0, 1, 2, 0, 1), 10) == 0.0
    # Rich connected pool -> unpenalized (1.0)
    rich_avail = (2, 3, 3, 2, 3, 3, 2, 2, 2)
    assert _min_pure_suit_shanten(rich_avail, 10) == 0
    assert _can_complete_pure_win(rich_avail, 10)
    assert _pure_suit_pool_feasibility(rich_avail, 10) == 1.0

    # End-to-end swap-floor conservation: Seat 2 holds 2 swap-locked Bing tiles (3B, 8B) from Seat 0,
    # leaving only 9 Bing tiles for Seat 3's 10 concealed slots -> Seat 3 pure_suit[B] MUST be 0.0!
    game = Game(seed=213)
    state = game.reset()
    state.phase = "play"
    state.swap_direction = 2  # Seat 0 gave to Seat 2
    state.swap_choices = [
        [parse_tile("3B"), parse_tile("5B"), parse_tile("8B")],
        [parse_tile("1W"), parse_tile("2W"), parse_tile("3W")],
        [parse_tile("1B"), parse_tile("2B"), parse_tile("6B")],
        [parse_tile("1T"), parse_tile("2T"), parse_tile("3T")],
    ]
    state.void_suits = [Suit.TIAO, Suit.BING, Suit.TIAO, Suit.TIAO]
    state.hands[0] = Hand.from_strings("5W 5W 5W 7W 9W 1B 2B 3B 4B 6B 2B".split())
    state.hands[0].add_meld(Meld(MeldKind.KONG, (parse_tile("1W"),) * 4, exposed=True))
    state.hands[2] = Hand.from_strings("3B 8B 4W 4W 6W 6W 7W 8W 9W 2W".split())
    state.hands[2].add_meld(Meld(MeldKind.KONG, (parse_tile("5B"),) * 4, exposed=True))
    state.hands[3] = Hand.from_strings("1B 2B 4B 4B 6W 7W 8W 9W 2W 3W".split())
    state.hands[3].add_meld(Meld(MeldKind.PONG, (parse_tile("8B"),) * 3, exposed=True))
    # Put enough Bing tiles into rivers so total visible Bing = 25 (remaining = 11),
    # minus Seat 2's 2 swap-locked Bing tiles (3B, 8B) -> only 9 available for Seat 3 (< 10 concealed!).
    state.rivers[0] = [parse_tile("2B"), parse_tile("3B"), parse_tile("7B")]
    state.rivers[1] = [parse_tile("6B"), parse_tile("3B"), parse_tile("6B"), parse_tile("7B"), parse_tile("9B"), parse_tile("1B")]
    state.rivers[2] = [parse_tile("9B"), parse_tile("9B"), parse_tile("1B")]
    state.rivers[3] = [parse_tile("4W"), parse_tile("8W"), parse_tile("3W"), parse_tile("4W"), parse_tile("7W")]

    public = from_engine(state, perspective_player=0).public
    evidence = analyze_opponent_discard_evidence(public)
    pressure = infer_suit_pressure(public)
    structures = infer_hand_structures(public, pressure, evidence)
    waits = infer_wait_beliefs(public, structures, evidence, infer_tile_location_beliefs(public))
    by_id = {h.player_id: h for h in infer_hand_type_beliefs(public, structures, waits, pressure)}

    assert pressure.get("B").remaining_count == 11
    assert pressure.get("B").flush_pressure_by_player[3] == 0.0
    assert by_id[3].pure_suit[2] == 0.0


def test_seven_pairs_pool_conservation_and_broken_pair_discount() -> None:
    """Real-time remaining-tile pair-slot conservation must zero out seven-pairs when
    fewer than 6 pair slots exist, flag 6-slot dead-waits, and discount self-broken pairs."""
    from decision_core.inference.hand_type_belief import _seven_pairs_pool_feasibility

    # Only 5 pair slots across non-void suits (W & T; void B) -> impossible (0.0)
    avail_5 = tuple([2, 2, 2, 2, 2, 1, 1, 1, 1] + [1] * 9 + [4] * 9)
    feas5, slots5 = _seven_pairs_pool_feasibility(avail_5, void_idx=2, concealed=13)
    assert slots5 == 5 and feas5 == 0.0

    # Exactly 6 pair slots (incl. one 4-of-a-kind = 2 pair slots) -> dead-wait only (0.22)
    avail_6 = tuple([4, 2, 2, 2, 2, 1, 1, 1, 1] + [1] * 9 + [0] * 9)
    feas6, slots6 = _seven_pairs_pool_feasibility(avail_6, void_idx=2, concealed=13)
    assert slots6 == 6 and feas6 == 0.22

    # Rich pool (>= 12 pair slots) -> unpenalized (1.0)
    avail_rich = tuple([2] * 18 + [0] * 9)
    feas_r, slots_r = _seven_pairs_pool_feasibility(avail_rich, void_idx=2, concealed=13)
    assert slots_r == 18 and feas_r == 1.0



