from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Any, Mapping

from decision_core.inference.hand_structure import HandStructureBelief
from decision_core.inference.hand_enumeration import (
    enumerate_all_hidden_hand_candidates,
    expected_tile_counts,
)
from decision_core.inference.hand_enumeration import HiddenHandCandidate
from decision_core.inference.hand_type_belief import HandTypeBelief
from decision_core.inference.opponent_evidence import OpponentDiscardEvidence
from decision_core.inference.tile_location import LOCATION_ORDER, TileLocationBelief
from decision_core.inference.trace import InferenceTrace
from decision_core.inference.wait_belief import OpponentWaitBelief, WaitPattern
from decision_core.types import PublicGameState
from engine.tiles import SUITS, Tile, tile_to_str


@dataclass(frozen=True, slots=True)
class InferenceBudget:
    """Deterministic resource limits for chained inference."""

    name: str
    max_depth: int
    max_iterations: int
    max_states: int

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("inference budget name must be non-empty")
        if self.max_depth < 0 or self.max_iterations < 0 or self.max_states <= 0:
            raise ValueError("invalid inference budget limits")

    @classmethod
    def for_name(cls, name: str) -> "InferenceBudget":
        values = {
            "fast": cls("fast", max_depth=0, max_iterations=1, max_states=512),
            "standard": cls("standard", max_depth=1, max_iterations=2, max_states=4096),
            "deep": cls("deep", max_depth=2, max_iterations=4, max_states=16384),
        }
        try:
            return values[name]
        except KeyError as exc:
            raise ValueError(f"unknown inference budget: {name!r}") from exc


@dataclass(frozen=True, slots=True)
class InferenceStep:
    depth: int
    max_location_delta: float
    max_wait_delta: float
    evidence: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "depth": self.depth,
            "max_location_delta": self.max_location_delta,
            "max_wait_delta": self.max_wait_delta,
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True, slots=True)
class JointInferenceResult:
    tile_locations: tuple[TileLocationBelief, ...]
    waits: tuple[OpponentWaitBelief, ...]
    hand_types: tuple[HandTypeBelief, ...]
    hand_candidates: Mapping[int, tuple[HiddenHandCandidate, ...]]
    steps: tuple[InferenceStep, ...]
    trace: InferenceTrace

    def to_dict(self) -> dict[str, Any]:
        return {
            "tile_locations": [item.to_dict() for item in self.tile_locations],
            "waits": [item.to_dict() for item in self.waits],
            "hand_types": [item.to_dict() for item in self.hand_types],
            "hand_candidates": {
                str(player_id): [item.to_dict() for item in candidates]
                for player_id, candidates in self.hand_candidates.items()
            },
            "steps": [item.to_dict() for item in self.steps],
            "trace": self.trace.to_dict(),
        }


def run_joint_inference(
    public: PublicGameState,
    *,
    tile_locations: tuple[TileLocationBelief, ...],
    structures: tuple[HandStructureBelief, ...],
    waits: tuple[OpponentWaitBelief, ...],
    hand_types: tuple[HandTypeBelief, ...],
    evidence: tuple[OpponentDiscardEvidence, ...] = (),
    budget: str | InferenceBudget = "standard",
) -> JointInferenceResult:
    """Run bounded, deterministic joint propagation across tile and hand beliefs.

    This is a conservation layer rather than a hidden-hand oracle. It combines
    the existing priors with discard, dingque, wait, and slot-size evidence,
    then projects every tile posterior back onto the available wall and player
    slots. Deeper budgets repeat the same bounded update and stop early when
    the posterior has converged.
    """

    limits = InferenceBudget.for_name(budget) if isinstance(budget, str) else budget
    current_locations = tuple(tile_locations)
    current_waits = tuple(waits)
    current_types = tuple(hand_types)
    current_candidates: Mapping[int, tuple[HiddenHandCandidate, ...]] = {}
    steps: list[InferenceStep] = []
    enumeration_count = 0
    evidence_names = (
        "tile_location_prior",
        "dingque_constraints",
        "discard_likelihood",
        "wait_distribution",
        "slot_conservation",
    )

    for depth in range(1, min(limits.max_depth, limits.max_iterations) + 1):
        updated_locations, step_enumeration_count, enumerated_candidates = _propagate_locations(
            public,
            current_locations,
            structures,
            current_waits,
            evidence,
            max_states=limits.max_states,
        )
        enumeration_count += step_enumeration_count
        current_candidates = enumerated_candidates
        updated_waits = _propagate_waits(public, updated_locations, structures, current_waits)
        updated_types = _propagate_hand_types(public, updated_waits, current_types, updated_locations)
        location_delta = _location_delta(current_locations, updated_locations)
        wait_delta = _wait_delta(current_waits, updated_waits)
        steps.append(
            InferenceStep(
                depth=depth,
                max_location_delta=location_delta,
                max_wait_delta=wait_delta,
                evidence=evidence_names,
            )
        )
        current_locations = updated_locations
        current_waits = updated_waits
        current_types = updated_types
        if max(location_delta, wait_delta) < 1e-4:
            break

    confidence = _trace_confidence(current_locations, current_waits, current_types, steps)
    trace = InferenceTrace(
        method="joint_conservation.v1",
        depth=len(steps),
        sample_count=enumeration_count,
        confidence=confidence,
        evidence_references=evidence_names,
        budget=limits.name,
    )
    return JointInferenceResult(
        tile_locations=current_locations,
        waits=current_waits,
        hand_types=current_types,
        hand_candidates=current_candidates,
        steps=tuple(steps),
        trace=trace,
    )


def _propagate_locations(
    public: PublicGameState,
    locations: tuple[TileLocationBelief, ...],
    structures: tuple[HandStructureBelief, ...],
    waits: tuple[OpponentWaitBelief, ...],
    evidence: tuple[OpponentDiscardEvidence, ...],
    *,
    max_states: int,
) -> tuple[
    tuple[TileLocationBelief, ...],
    int,
    Mapping[int, tuple[HiddenHandCandidate, ...]],
]:
    structures_by_player = {item.player_id: item for item in structures}
    waits_by_player = {item.player_id: item for item in waits}
    evidence_by_player = {item.player_id: item for item in evidence}
    max_candidates = max(4, min(16, max_states // 1024))
    enumerated = enumerate_all_hidden_hand_candidates(
        public,
        structures,
        locations,
        evidence,
        max_candidates_per_player=max_candidates,
    )
    expected_by_player = {
        player_id: expected_tile_counts(candidates)
        for player_id, candidates in enumerated.items()
    }
    enumeration_count = sum(len(candidates) for candidates in enumerated.values())
    players_by_location = {
        "next": next((p for p in public.players if p.relative_position == 1), None),
        "across": next((p for p in public.players if p.relative_position == 2), None),
        "previous": next((p for p in public.players if p.relative_position == 3), None),
    }
    updated: list[TileLocationBelief] = []
    for location in locations[:max_states]:
        if location.unresolved_count <= 0:
            updated.append(location)
            continue
        tile = Tile.from_index(location.tile_index)
        scores: dict[str, float] = {}
        for slot in LOCATION_ORDER:
            prior = max(0.0, float(location.probabilities.get(slot, 0.0)))
            if slot == "wall":
                likelihood = 1.0 + _wall_horizon(public)
            else:
                player = players_by_location[slot]
                if player is None:
                    likelihood = 0.0
                else:
                    structure = structures_by_player.get(player.player_id)
                    wait = waits_by_player.get(player.player_id)
                    item_evidence = evidence_by_player.get(player.player_id)
                    suit_weight = (
                        structure.suit_distribution[SUITS.index(tile.suit)]
                        if structure is not None
                        else 1.0 / 3.0
                    )
                    wait_weight = (
                        wait.tile_probabilities[location.tile_index]
                        if wait is not None
                        else 0.0
                    )
                    void = player.void_suit.value
                    void_factor = 0.12 if void == tile.suit.value else 1.0
                    retention_factor = _retention_factor(item_evidence, tile.suit.value)
                    if item_evidence is not None and location.tile_index < len(item_evidence.tile_discard_counts):
                        discarded_copies = item_evidence.tile_discard_counts[location.tile_index]
                        if discarded_copies:
                            # A discard is strong evidence against a concealed
                            # copy, while repeated-copy exceptions remain soft.
                            retention_factor *= max(0.15, 0.45 ** discarded_copies)
                    expected_counts = expected_by_player.get(player.player_id)
                    occupancy = (
                        expected_counts[location.tile_index]
                        / max(1.0, float(player.concealed_count.value or 1))
                        if expected_counts is not None
                        else 0.0
                    )
                    # A wait raises the chance that the tile is being held as
                    # part of a live shape. Dingque and release evidence lower
                    # it. Every term remains a soft likelihood.
                    likelihood = void_factor * retention_factor * (
                        0.35 + 0.65 * suit_weight + 1.5 * wait_weight
                    ) * max(0.25, 0.55 + 1.4 * occupancy)
            scores[slot] = prior * max(0.0, likelihood)
        probabilities = _normalize(scores)
        updated.append(
            replace(
                location,
                probabilities=probabilities,
                status=location.status,
                confidence=min(0.85, location.confidence + 0.05),
                evidence=tuple(dict.fromkeys(location.evidence + ("joint slot conservation",))),
            )
        )

    updated = _project_slot_totals(public, tuple(updated))
    return tuple(updated), enumeration_count, enumerated


def _propagate_waits(
    public: PublicGameState,
    locations: tuple[TileLocationBelief, ...],
    structures: tuple[HandStructureBelief, ...],
    waits: tuple[OpponentWaitBelief, ...],
) -> tuple[OpponentWaitBelief, ...]:
    location_by_index = {item.tile_index: item for item in locations}
    structures_by_player = {item.player_id: item for item in structures}
    result: list[OpponentWaitBelief] = []
    for wait in waits:
        structure = structures_by_player.get(wait.player_id)
        tile_scores: list[float] = []
        location_name = _relative_location(wait.relative_position)
        for index in range(27):
            old = max(0.0, wait.tile_probabilities[index])
            location = location_by_index.get(index)
            wall_probability = location.probabilities.get("wall", 0.0) if location else 0.0
            own_slot_probability = location.probabilities.get(location_name, 0.0) if location else 0.0
            suit_weight = (
                structure.suit_distribution[SUITS.index(Tile.from_index(index).suit)]
                if structure is not None
                else 1.0 / 3.0
            )
            # A wait needs the tile to remain outside the opponent's concealed
            # hand. Wall probability is the strongest public signal, while a
            # high own-slot probability suppresses impossible waits softly.
            availability = max(0.0, 0.2 + 0.8 * wall_probability + 0.2 * suit_weight - 0.5 * own_slot_probability)
            tile_scores.append(old * availability)
        total_old = sum(max(0.0, value) for value in wait.tile_probabilities)
        total_new = sum(tile_scores)
        if total_new > 0.0 and total_old > 0.0:
            scale = total_old / total_new
            probabilities = tuple(max(0.0, min(1.0, value * scale)) for value in tile_scores)
        else:
            probabilities = tuple(tile_scores)
        ranked = sorted(range(27), key=lambda index: probabilities[index], reverse=True)
        patterns = tuple(
            WaitPattern(
                waits=tuple(tile_to_str(Tile.from_index(index)) for index in ranked[start : start + 2]),
                probability=min(1.0, sum(probabilities[index] for index in ranked[start : start + 2])),
                evidence=("joint tile conservation", "wall availability", "opponent slot constraint"),
            )
            for start in range(0, min(4, len(ranked)), 2)
        )
        result.append(
            replace(
                wait,
                tile_probabilities=probabilities,
                patterns=patterns,
                confidence=min(0.85, wait.confidence + 0.05),
            )
        )
    return tuple(result)


def _propagate_hand_types(
    public: PublicGameState,
    waits: tuple[OpponentWaitBelief, ...],
    hand_types: tuple[HandTypeBelief, ...],
    locations: tuple[TileLocationBelief, ...],
) -> tuple[HandTypeBelief, ...]:
    waits_by_player = {item.player_id: item for item in waits}
    wall_probability = sum(item.probabilities.get("wall", 0.0) for item in locations) / max(1, len(locations))
    result: list[HandTypeBelief] = []
    for item in hand_types:
        wait = waits_by_player.get(item.player_id)
        if wait is None:
            result.append(item)
            continue
        completion = min(1.0, wait.tenpai_probability * (0.35 + 0.65 * wall_probability))
        before_wall = min(1.0, completion * max(0.05, min(0.95, 1.0 - _wall_count(public) / 108.0)))
        result.append(
            replace(
                item,
                completion_probability=completion,
                completion_before_wall_probability=before_wall,
                confidence=min(0.85, item.confidence + 0.05),
            )
        )
    return tuple(result)


def _project_slot_totals(public: PublicGameState, locations: tuple[TileLocationBelief, ...]) -> tuple[TileLocationBelief, ...]:
    target = _slot_targets(public)
    unresolved_total = sum(item.unresolved_count for item in locations)
    target_total = sum(target.values())
    if unresolved_total <= 0 or target_total <= 0:
        return locations
    target = {key: value * unresolved_total / target_total for key, value in target.items()}
    projected = list(locations)
    for _ in range(2):
        current = {
            slot: sum(item.unresolved_count * item.probabilities.get(slot, 0.0) for item in projected)
            for slot in LOCATION_ORDER
        }
        for index, item in enumerate(projected):
            if item.unresolved_count <= 0:
                continue
            scaled = {
                slot: item.probabilities.get(slot, 0.0) * (target[slot] / current[slot] if current[slot] > 1e-9 else 1.0)
                for slot in LOCATION_ORDER
            }
            projected[index] = replace(item, probabilities=_normalize(scaled))
    return tuple(projected)


def _slot_targets(public: PublicGameState) -> dict[str, float]:
    result = {"wall": float(max(0, _wall_count(public)))}
    for slot, relative in (("next", 1), ("across", 2), ("previous", 3)):
        player = next((item for item in public.players if item.relative_position == relative), None)
        result[slot] = float(max(0, player.concealed_count.value or 0)) if player is not None else 0.0
    return result


def _normalize(scores: dict[str, float]) -> dict[str, float]:
    cleaned = {key: max(0.0, float(value)) if isfinite(float(value)) else 0.0 for key, value in scores.items()}
    total = sum(cleaned.values())
    if total <= 0.0:
        return {key: 1.0 / len(LOCATION_ORDER) for key in LOCATION_ORDER}
    return {key: cleaned.get(key, 0.0) / total for key in LOCATION_ORDER}


def _relative_location(relative_position: int) -> str:
    return {1: "next", 2: "across", 3: "previous"}.get(relative_position, "wall")


def _retention_factor(evidence: OpponentDiscardEvidence | None, suit: str) -> float:
    if evidence is None:
        return 1.0
    index = next((index for index, item in enumerate(SUITS) if item.value == suit), None)
    if index is None:
        return 1.0
    return max(0.15, min(1.5, 0.55 + evidence.suit_retention_rates[index]))


def _wall_horizon(public: PublicGameState) -> float:
    return max(0.0, min(1.0, _wall_count(public) / 108.0))


def _wall_count(public: PublicGameState) -> int:
    return int(public.wall_count.value or 0)


def _location_delta(before: tuple[TileLocationBelief, ...], after: tuple[TileLocationBelief, ...]) -> float:
    return max(
        (
            abs(before_item.probabilities.get(slot, 0.0) - after_item.probabilities.get(slot, 0.0))
            for before_item, after_item in zip(before, after)
            for slot in LOCATION_ORDER
        ),
        default=0.0,
    )


def _wait_delta(before: tuple[OpponentWaitBelief, ...], after: tuple[OpponentWaitBelief, ...]) -> float:
    return max(
        (
            abs(before_item.tile_probabilities[index] - after_item.tile_probabilities[index])
            for before_item, after_item in zip(before, after)
            for index in range(27)
        ),
        default=0.0,
    )


def _trace_confidence(
    locations: tuple[TileLocationBelief, ...],
    waits: tuple[OpponentWaitBelief, ...],
    hand_types: tuple[HandTypeBelief, ...],
    steps: list[InferenceStep],
) -> float:
    values = [
        *(item.confidence for item in locations),
        *(item.confidence for item in waits),
        *(item.confidence for item in hand_types),
    ]
    base = min(values) if values else 0.0
    if steps:
        base = min(0.95, base + 0.05 * len(steps))
    return max(0.0, min(1.0, base))
