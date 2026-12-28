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

