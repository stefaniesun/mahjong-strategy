from __future__ import annotations

from decision_core.adapters.from_engine import from_engine
from decision_core.inference.hand_structure import infer_hand_structures
from decision_core.inference.hand_type_belief import infer_hand_type_beliefs
from decision_core.inference.joint_inference import run_joint_inference
from decision_core.inference.opponent_evidence import analyze_opponent_discard_evidence
from decision_core.inference.suit_pressure import infer_suit_pressure
from decision_core.inference.tile_location import LOCATION_ORDER, infer_tile_location_beliefs
from decision_core.inference.wait_belief import infer_wait_beliefs
from engine.game import Game


def _inputs(seed: int = 101):
    game = Game(seed=seed)
    state = game.reset()
    public = from_engine(state, perspective_player=0).public
    evidence = analyze_opponent_discard_evidence(public)
    pressure = infer_suit_pressure(public)
    structures = infer_hand_structures(public, pressure, evidence)
    locations = infer_tile_location_beliefs(public)
    waits = infer_wait_beliefs(public, structures, evidence, locations)
    hand_types = infer_hand_type_beliefs(public, structures, waits, pressure)
    return public, locations, structures, waits, hand_types, evidence


def test_deep_joint_inference_is_deterministic_and_bounded() -> None:
    args = _inputs()
    first = run_joint_inference(
        args[0],
        tile_locations=args[1],
        structures=args[2],
        waits=args[3],
        hand_types=args[4],
        evidence=args[5],
        budget="deep",
    )
    second = run_joint_inference(
        args[0],
        tile_locations=args[1],
        structures=args[2],
        waits=args[3],
        hand_types=args[4],
        evidence=args[5],
        budget="deep",
    )

    assert first.to_dict() == second.to_dict()
    assert first.trace.depth <= 2
    assert first.trace.method == "joint_conservation.v1"
    assert first.trace.sample_count > 0
    assert all(
        0.0 <= value <= 1.0
        for item in first.tile_locations
        for value in item.probabilities.values()
    )
    assert all(
        0.0 <= value <= 1.0
        for item in first.waits
        for value in item.tile_probabilities
    )
    assert all(
        all(value == 0.0 for value in item.probabilities.values())
        for item in first.tile_locations
        if item.unresolved_count == 0
    )


def test_joint_location_posteriors_preserve_global_slot_totals() -> None:
    public, locations, structures, waits, hand_types, evidence = _inputs(103)
    result = run_joint_inference(
        public,
        tile_locations=locations,
        structures=structures,
        waits=waits,
        hand_types=hand_types,
        evidence=evidence,
        budget="deep",
    )

    unresolved = sum(item.unresolved_count for item in result.tile_locations)
    targets = {
        "wall": public.wall_count.value,
        "next": next(item for item in public.players if item.relative_position == 1).concealed_count.value,
        "across": next(item for item in public.players if item.relative_position == 2).concealed_count.value,
        "previous": next(item for item in public.players if item.relative_position == 3).concealed_count.value,
    }
    target_total = sum(targets.values())
    for slot in LOCATION_ORDER:
        observed = sum(item.unresolved_count * item.probabilities[slot] for item in result.tile_locations)
        expected = targets[slot] * unresolved / target_total
        assert abs(observed - expected) < 0.05


def test_propagate_waits_rewards_joint_shape_support_and_blocks_self_locked_tile() -> None:
    """P17-A regression: joint wait propagation must NOT invert active-suit waits
    via wall - own_slot, and must zero a wait whose only unresolved copy is locked
    in the opponent's own hand (e.g. swap_floor)."""
    from dataclasses import replace
    from decision_core.inference.joint_inference import _propagate_waits
    from decision_core.inference.wait_belief import OpponentWaitBelief

    public, locations, structures, waits, _hand_types, evidence = _inputs(105)
    target_wait = next(w for w in waits if w.relative_position == 1)
    # Construct two equal-prior candidate waits:
    #   idx 4 (5W): neighbors 3W/4W/6W/7W have HIGH 'next' holding prob, U=3
    #   idx 13 (5T): neighbors have LOW 'next' holding prob, high wall prob, U=3
    #   idx 0 (1W): U=1 and p_own == 1.0 (locked in next's hand -> cannot wait on it)
    probs = [0.0] * 27
    probs[0] = 0.2
    probs[4] = 0.2
    probs[13] = 0.2
    custom_wait = replace(target_wait, tile_probabilities=tuple(probs))

    custom_locs = []
    for loc in locations:
        i = loc.tile_index
        if i == 0:
            custom_locs.append(replace(loc, unresolved_count=1, probabilities={"wall": 0.0, "next": 1.0, "across": 0.0, "previous": 0.0}))
        elif i in (2, 3, 4, 5, 6):  # 3W..7W strong 'next' suit
            custom_locs.append(replace(loc, unresolved_count=3, probabilities={"wall": 0.25, "next": 0.55, "across": 0.10, "previous": 0.10}))
        elif i in (11, 12, 13, 14, 15):  # 3T..7T weak 'next' suit (high wall)
            custom_locs.append(replace(loc, unresolved_count=3, probabilities={"wall": 0.80, "next": 0.05, "across": 0.08, "previous": 0.07}))
        else:
            custom_locs.append(loc)

    updated = _propagate_waits(public, tuple(custom_locs), structures, (custom_wait,), evidence)[0]
    assert updated.tile_probabilities[0] == 0.0
    assert updated.tile_probabilities[4] > updated.tile_probabilities[13]


def test_dead_isolated_tile_receives_wall_prior_and_preserves_slot_totals() -> None:
    """Dead-isolated tile (1 free copy, 0 free sequence partners) must get a higher wall
    posterior than live tiles in the same suit while preserving global slot totals."""
    from engine.hand import Hand
    from engine.meld import Meld, MeldKind
    from engine.tiles import Suit, parse_tile

    game = Game(seed=211)
    state = game.reset()
    state.phase = "play"
    state.void_suits = [Suit.TIAO, Suit.BING, Suit.TIAO, Suit.TIAO]
    state.hands[0] = Hand.from_strings("5W 5W 5W 7W 9W 1B 2B 3B 4B 6B 2B".split())
    state.hands[0].add_meld(Meld(MeldKind.KONG, (parse_tile("1W"),) * 4, exposed=True))
    # Exhaust all 4 copies of 8B (3 in Seat 3 pong + 1 in Seat 1 river) and 3 copies of 9B -> 9B is dead-isolated.
    state.hands[3].add_meld(Meld(MeldKind.PONG, (parse_tile("8B"),) * 3, exposed=True))
    state.rivers[1] = [parse_tile("8B"), parse_tile("9B"), parse_tile("6B"), parse_tile("6B")]
    state.rivers[2] = [parse_tile("9B"), parse_tile("9B"), parse_tile("3W"), parse_tile("3W")]
    state.rivers[3] = [parse_tile("4W"), parse_tile("8W"), parse_tile("3W"), parse_tile("4W"), parse_tile("7W")]
    state.wall = state.wall[:6]

    public = from_engine(state, perspective_player=0).public
    evidence = analyze_opponent_discard_evidence(public)
    pressure = infer_suit_pressure(public)
    structures = infer_hand_structures(public, pressure, evidence)
    locations = infer_tile_location_beliefs(public)
    waits = infer_wait_beliefs(public, structures, evidence, locations)
    hand_types = infer_hand_type_beliefs(public, structures, waits, pressure)
    result = run_joint_inference(
        public,
        tile_locations=locations,
        structures=structures,
        waits=waits,
        hand_types=hand_types,
        evidence=evidence,
        budget="deep",
    )

    by_tile = {loc.tile: loc for loc in result.tile_locations}
    assert "dead_isolated_wall_prior" in by_tile["9B"].evidence
    assert by_tile["9B"].probabilities["wall"] > 0.40
    assert by_tile["9B"].probabilities["wall"] > by_tile["7B"].probabilities["wall"] * 2.0
    unresolved = sum(item.unresolved_count for item in result.tile_locations)
    targets = {
        "wall": public.wall_count.value,
        "next": next(item for item in public.players if item.relative_position == 1).concealed_count.value,
        "across": next(item for item in public.players if item.relative_position == 2).concealed_count.value,
        "previous": next(item for item in public.players if item.relative_position == 3).concealed_count.value,
    }
    target_total = sum(targets.values())
    for slot in LOCATION_ORDER:
        observed = sum(item.unresolved_count * item.probabilities[slot] for item in result.tile_locations)
        expected = targets[slot] * unresolved / target_total
        assert abs(observed - expected) < 0.15


