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
