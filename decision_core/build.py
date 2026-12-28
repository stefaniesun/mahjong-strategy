from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from decision_core.adapters.from_engine import from_engine
from decision_core.candidate_features import build_discard_candidate_table
from decision_core.contract import DecisionContract, decision_contract_v1
from decision_core.decision_importance import assess_decision_importance
from decision_core.inference.hand_structure import infer_hand_structures
from decision_core.inference.hand_type_belief import infer_hand_type_beliefs
from decision_core.inference.opponent_evidence import analyze_opponent_discard_evidence
from decision_core.inference.suit_pressure import infer_suit_pressure
from decision_core.inference.tile_location import infer_tile_location_beliefs
from decision_core.inference.wait_belief import infer_wait_beliefs
from decision_core.inference.joint_inference import run_joint_inference
from decision_core.inference.endgame import analyze_endgame
from decision_core.inference.own_hand import infer_own_hand_structure, infer_own_hand_type_belief
from decision_core.big_hand_assist import simulate_big_hand_assist
from decision_core.strategy_context import derive_strategy_context
from decision_core.types import DecisionSnapshot, PublicEvent
from engine.actions import Action
from engine.game import Game
from engine.state import GameState
from engine.tiles import tile_to_str


def build_decision_snapshot(
    state: GameState,
    perspective_player: int,
    *,
    legal_actions: Sequence[Action | Mapping[str, Any]] | None = None,
    public_events: Sequence[PublicEvent] | None = None,
    contract: DecisionContract | None = None,
) -> DecisionSnapshot:
    """Build the complete structured decision base from one public viewpoint."""

    contract = contract or decision_contract_v1()
    action_dicts = tuple(_action_to_dict(action) for action in legal_actions) if legal_actions is not None else None
    initial = from_engine(
        state,
        perspective_player,
        contract=contract,
        legal_actions=action_dicts,
    )
    if public_events is not None:
        initial = replace(initial, public=replace(initial.public, events=tuple(public_events)))
    public = initial.public
    own_hand = infer_own_hand_structure(public)
    locations = infer_tile_location_beliefs(public)
    pressure = infer_suit_pressure(public)
    own_hand_type = infer_own_hand_type_belief(public, own_hand, pressure)
    evidence = analyze_opponent_discard_evidence(public)
    structures = infer_hand_structures(public, pressure, evidence)
    waits = infer_wait_beliefs(public, structures, evidence, locations)
    hand_types = infer_hand_type_beliefs(public, structures, waits, pressure)
    candidates = build_discard_candidate_table(
        public,
        tile_locations=locations,
        opponent_waits=waits,
        contract=contract,
    )
    endgame = analyze_endgame(
        public,
        waits=waits,
        tile_locations=locations,
        candidates=candidates,
        chain_depth=0,
        confidence=0.0,
    )
    strategy = derive_strategy_context(
        public,
        candidates=candidates,
        opponent_waits=waits,
        hand_types=hand_types,
        suit_pressure=pressure,
        own_hand=own_hand,
        endgame=endgame,
    )
    importance = assess_decision_importance(public, candidates, strategy)
    base_locations = locations
    base_waits = waits
    base_hand_types = hand_types
    joint = run_joint_inference(
        public,
        tile_locations=base_locations,
        structures=structures,
        waits=base_waits,
        hand_types=base_hand_types,
        evidence=evidence,
        budget=importance.inference_budget,
    )
    locations = joint.tile_locations
    waits = joint.waits
    hand_types = joint.hand_types
    # Only rebuild action consequences when the joint pass actually ran propagation steps.
    if joint.steps:
        candidates = build_discard_candidate_table(
            public,
            tile_locations=locations,
            opponent_waits=waits,
            contract=contract,
        )
        endgame = analyze_endgame(
            public,
            waits=waits,
            tile_locations=locations,
            candidates=candidates,
            chain_depth=joint.trace.depth,
            confidence=joint.trace.confidence,
        )
        strategy = derive_strategy_context(
            public,
            candidates=candidates,
            opponent_waits=waits,
            hand_types=hand_types,
            suit_pressure=pressure,
            own_hand=own_hand,
            endgame=endgame,
        )
        importance = assess_decision_importance(public, candidates, strategy)
    # A tail state with credible multi-opponent wait risk upgrades itself to
    # the deep budget even when the first importance pass was conservative.
    if endgame.deep_analysis_required and joint.trace.budget != "deep":
        joint = run_joint_inference(
            public,
            tile_locations=base_locations,
            structures=structures,
            waits=base_waits,
            hand_types=base_hand_types,
            evidence=evidence,
            budget="deep",
        )
        locations = joint.tile_locations
        waits = joint.waits
        hand_types = joint.hand_types
        candidates = build_discard_candidate_table(
            public,
            tile_locations=locations,
            opponent_waits=waits,
            contract=contract,
        )
        endgame = analyze_endgame(
            public,
            waits=waits,
            tile_locations=locations,
            candidates=candidates,
            chain_depth=joint.trace.depth,
            confidence=joint.trace.confidence,
        )
        strategy = derive_strategy_context(
            public,
            candidates=candidates,
            opponent_waits=waits,
            hand_types=hand_types,
            suit_pressure=pressure,
            own_hand=own_hand,
            endgame=endgame,
        )
        importance = assess_decision_importance(public, candidates, strategy)
    base_snapshot = replace(
        initial,
        derived={
            "suit_pressure": pressure,
            "opponent_discard_evidence": evidence,
            "strategy_context": strategy,
            "decision_importance": importance,
            "endgame_analysis": endgame,
            "own_hand_structure": own_hand,
            "own_hand_type": own_hand_type,
        },
        beliefs={
            "tile_location": locations,
            "opponent_hand_structure": structures,
            "opponent_wait": waits,
            "opponent_hand_type": hand_types,
            "opponent_hand_candidates": joint.hand_candidates,
            "inference_provenance": joint.trace.to_dict(),
        },
        candidates={"table": candidates},
        metadata={
            "source": "engine",
            "perspective_player": perspective_player,
            "inference_budget": joint.trace.budget,
            "inference_trace": joint.trace.to_dict(),
            "inference_steps": [step.to_dict() for step in joint.steps],
        },
    )
    big_hand = simulate_big_hand_assist(base_snapshot)
    return replace(
        base_snapshot,
        derived={**base_snapshot.derived, "big_hand_assist": big_hand},
    )


def build_from_game(
    game: Game,
    perspective_player: int,
    *,
    contract: DecisionContract | None = None,
) -> DecisionSnapshot:
    if game.state is None:
        raise RuntimeError("game has not been reset")
    actions = game.legal_actions(perspective_player)
    return build_decision_snapshot(
        game.state,
        perspective_player,
        legal_actions=actions,
        contract=contract,
    )


def _action_to_dict(action: Action | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(action, Mapping):
        return dict(action)
    result: dict[str, Any] = {"kind": action.kind.value}
    if action.tile is not None:
        result["tile"] = tile_to_str(action.tile)
    if action.tiles:
        result["tiles"] = [tile_to_str(tile) for tile in action.tiles]
    if action.suit is not None:
        result["suit"] = action.suit.value
    if action.kong_kind is not None:
        result["kong_kind"] = action.kong_kind.value
    return result


