from __future__ import annotations

from dataclasses import dataclass, replace
from math import exp, isfinite
from typing import Any, Mapping

from decision_core.inference.hand_structure import HandStructureBelief
from decision_core.inference.hand_enumeration import (
    enumerate_all_hidden_hand_candidates,
    expected_tile_counts,
)
from decision_core.inference.hand_enumeration import HiddenHandCandidate
from decision_core.inference.hand_type_belief import HandTypeBelief
from decision_core.inference.opponent_evidence import OpponentDiscardEvidence
from decision_core.inference.tile_location import (
    LOCATION_ORDER,
    TileLocationBelief,
    compute_swap_floors_by_slot,
)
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
    base_waits = tuple(waits)
    current_locations = tuple(tile_locations)
    current_waits = base_waits
    current_types = tuple(hand_types)
    current_candidates: Mapping[int, tuple[HiddenHandCandidate, ...]] = {}
    steps: list[InferenceStep] = []
    enumeration_count = 0
    evidence_names = (
        "tile_location_prior",
        "dingque_constraints",
        "discard_likelihood",
        "pure_suit_secondary_inference",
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
            hand_types=current_types,
            max_states=limits.max_states,
        )
        enumeration_count += step_enumeration_count
        current_candidates = enumerated_candidates
        updated_waits = _propagate_waits(
            public,
            updated_locations,
            structures,
            base_waits,
            evidence,
            hand_types=current_types,
        )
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

    if steps:
        current_locations = _apply_dead_isolated_wall_prior(public, current_locations)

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


def _pure_suit_factor(
    hand_type: HandTypeBelief | None,
    suit_index: int,
    void_suit: str | None,
    *,
    boost_scale: float,
    suppress_scale: float,
    min_floor: float,
) -> float:
    """Secondary-inference multiplier from an opponent's inferred pure-suit probability.

    When an opponent has strong pure-suit probability (>0.45) in suit F, unseen tiles of suit F
    are pulled into their hand/wait distribution while tiles of the non-void non-F suit are
    pushed out toward the wall and other seats.
    """
    if hand_type is None:
        return 1.0
    best_idx = max(range(3), key=lambda i: hand_type.pure_suit[i])
    best_prob = hand_type.pure_suit[best_idx]
    if best_prob <= 0.45:
        return 1.0
    excess = min(1.0, (best_prob - 0.45) / 0.50)
    if suit_index == best_idx:
        return 1.0 + boost_scale * excess
    if void_suit is not None and SUITS[suit_index].value == void_suit:
        return 1.0
    return max(min_floor, 1.0 - suppress_scale * excess)


def _propagate_locations(
    public: PublicGameState,
    locations: tuple[TileLocationBelief, ...],
    structures: tuple[HandStructureBelief, ...],
    waits: tuple[OpponentWaitBelief, ...],
    evidence: tuple[OpponentDiscardEvidence, ...],
    *,
    hand_types: tuple[HandTypeBelief, ...] = (),
    max_states: int,
) -> tuple[
    tuple[TileLocationBelief, ...],
    int,
    Mapping[int, tuple[HiddenHandCandidate, ...]],
]:
    structures_by_player = {item.player_id: item for item in structures}
    waits_by_player = {item.player_id: item for item in waits}
    evidence_by_player = {item.player_id: item for item in evidence}
    types_by_player = {item.player_id: item for item in hand_types}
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
    swap_floors = compute_swap_floors_by_slot(public)
    updated: list[TileLocationBelief] = []
    for location in locations[:max_states]:
        if location.unresolved_count <= 0:
            updated.append(location)
            continue
        tile = Tile.from_index(location.tile_index)
        suit_base = (location.tile_index // 9) * 9
        rank_in_suit = location.tile_index % 9
        fixed_for_tile = {
            slot: min(location.unresolved_count, vec[location.tile_index])
            for slot, vec in swap_floors.items()
            if vec[location.tile_index] > 0
        }
        fixed_sum = min(location.unresolved_count, sum(fixed_for_tile.values()))
        free_unresolved = max(0, location.unresolved_count - fixed_sum)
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
                    # Adjacent wait tiles imply holding neighboring shape tiles, whereas
                    # waiting on tile T itself lowers the likelihood T is already in hand.
                    adj_wait = 0.0
                    if wait is not None:
                        if rank_in_suit > 0:
                            adj_wait += wait.tile_probabilities[suit_base + rank_in_suit - 1]
                        if rank_in_suit < 8:
                            adj_wait += wait.tile_probabilities[suit_base + rank_in_suit + 1]
                    wait_absent_factor = max(0.30, 1.0 - 0.60 * wait_weight)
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
                    pure_factor = _pure_suit_factor(
                        types_by_player.get(player.player_id),
                        SUITS.index(tile.suit),
                        void,
                        boost_scale=0.85,
                        suppress_scale=0.82,
                        min_floor=0.18,
                    )
                    likelihood = (
                        void_factor
                        * retention_factor
                        * wait_absent_factor
                        * pure_factor
                        * (0.35 + 0.65 * suit_weight + 0.35 * adj_wait)
                        * max(0.25, 0.55 + 1.4 * occupancy)
                    )
            scores[slot] = prior * max(0.0, likelihood)
        free_probs = _normalize(scores)
        if fixed_sum > 0:
            probabilities = {
                slot: (fixed_for_tile.get(slot, 0) + free_unresolved * free_probs[slot]) / location.unresolved_count
                for slot in LOCATION_ORDER
            }
        else:
            probabilities = free_probs
        updated.append(
            replace(
                location,
                probabilities=probabilities,
                status=location.status,
                confidence=min(0.85, location.confidence + 0.05),
                evidence=tuple(dict.fromkeys(location.evidence + ("joint slot conservation",))),
            )
        )

    updated = _project_slot_totals(public, tuple(updated), swap_floors=swap_floors)
    return tuple(updated), enumeration_count, enumerated


def _propagate_waits(
    public: PublicGameState,
    locations: tuple[TileLocationBelief, ...],
    structures: tuple[HandStructureBelief, ...],
    waits: tuple[OpponentWaitBelief, ...],
    evidence: tuple[OpponentDiscardEvidence, ...] = (),
    *,
    hand_types: tuple[HandTypeBelief, ...] = (),
) -> tuple[OpponentWaitBelief, ...]:
    """Propagate joint tile-location posteriors onto opponent wait beliefs.

    Computes the posterior from the base wait prior and updated tile locations
    (never squaring evidence across deeper iterations):
    - External-copy existence ``p_ext_any = 1 - p_own^U`` suppresses waits whose
      remaining unresolved copies are locked inside the opponent's own hand
      (e.g., via swap-three floors).
    - Shape support combines the opponent's joint holding probabilities on
      adjacent run tiles (``i±1, i±2``) and pair/shanpon tiles (``i``), so
      waits consistent with tiles the opponent is actually likely to hold gain
      posterior mass instead of being inverted by ``wall - own_slot``.
    """
    location_by_index = {item.tile_index: item for item in locations}
    types_by_player = {item.player_id: item for item in hand_types}
    players_by_id = {player.player_id: player for player in public.players}
    u_vec = tuple(
        max(0, int(location_by_index[idx].unresolved_count)) if idx in location_by_index else 0
        for idx in range(27)
    )
    result: list[OpponentWaitBelief] = []
    for wait in waits:
        player = players_by_id.get(wait.player_id)
        meld_count = len(player.melds.value or ()) if player is not None and player.melds.value is not None else 0
        hand_type = types_by_player.get(wait.player_id)
        void_suit = player.void_suit.value if player is not None else None
        location_name = _relative_location(wait.relative_position)
        p_own = [
            max(0.0, min(1.0, float(location_by_index[idx].probabilities.get(location_name, 0.0))))
            if idx in location_by_index and u_vec[idx] > 0
            else 0.0
            for idx in range(27)
        ]
        p_has = [
            (1.0 - (1.0 - p_own[idx]) ** u_vec[idx]) if u_vec[idx] > 0 else 0.0
            for idx in range(27)
        ]
        tile_scores: list[float] = []
        for index in range(27):
            old = max(0.0, wait.tile_probabilities[index])
            u = u_vec[index]
            if old <= 0.0 or u <= 0:
                tile_scores.append(0.0)
                continue
            p_ext_any = 1.0 - (p_own[index] ** u)
            if p_ext_any <= 1e-6:
                tile_scores.append(0.0)
                continue
            ext_factor = 0.25 + 0.75 * p_ext_any

            base = (index // 9) * 9
            rank = index % 9
            low_run_p = (p_has[base + rank - 2] * p_has[base + rank - 1]) if rank >= 2 else 0.0
            kan_p = (p_has[base + rank - 1] * p_has[base + rank + 1]) if 1 <= rank <= 7 else 0.0
            high_run_p = (p_has[base + rank + 1] * p_has[base + rank + 2]) if rank <= 6 else 0.0
            e_ext = u * (1.0 - p_own[index])
            pair_p = p_has[index] if e_ext > 0.1 else 0.0
            if meld_count >= 3:
                shape_p = 0.25 * (low_run_p + kan_p + high_run_p) + 1.35 * pair_p
            else:
                shape_p = (low_run_p + 0.55 * kan_p + high_run_p) + 0.50 * pair_p

            s_idx = index // 9
            pure_wait_factor = _pure_suit_factor(
                hand_type,
                s_idx,
                void_suit,
                boost_scale=0.70,
                suppress_scale=0.85,
                min_floor=0.15,
            )
            tile_scores.append(old * ext_factor * (0.60 + 1.00 * shape_p) * pure_wait_factor)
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
                evidence=("joint tile conservation", "external copy availability", "joint shape support"),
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
    wall_count = max(0, _wall_count(public))
    wall_rem_factor = 0.0 if wall_count == 0 else min(0.98, 1.0 - exp(-wall_count / 24.0))
    result: list[HandTypeBelief] = []
    for item in hand_types:
        wait = waits_by_player.get(item.player_id)
        if wait is None:
            result.append(item)
            continue
        completion = min(1.0, wait.tenpai_probability * (0.35 + 0.65 * wall_probability))
        before_wall = min(1.0, completion * wall_rem_factor)
        result.append(
            replace(
                item,
                completion_probability=completion,
                completion_before_wall_probability=before_wall,
                confidence=min(0.85, item.confidence + 0.05),
            )
        )
    return tuple(result)


def _is_dead_isolated_tile(free_counts: tuple[int, ...] | list[int], idx: int) -> bool:
    """True when `idx` has exactly 1 free unseen copy and cannot form any sequence in `free_counts`.

    Such a tile cannot form a pair, triplet, or sequence for any opponent without
    already-consumed tiles, so strong-table empirical wall probability is ~85% (vs ~58% prior).
    """
    if free_counts[idx] != 1:
        return False
    base = (idx // 9) * 9
    r = idx % 9
    if r >= 2 and free_counts[base + r - 2] > 0 and free_counts[base + r - 1] > 0:
        return False
    if 1 <= r <= 7 and free_counts[base + r - 1] > 0 and free_counts[base + r + 1] > 0:
        return False
    if r <= 6 and free_counts[base + r + 1] > 0 and free_counts[base + r + 2] > 0:
        return False
    return True


def _apply_dead_isolated_wall_prior(
    public: PublicGameState,
    locations: tuple[TileLocationBelief, ...],
) -> tuple[TileLocationBelief, ...]:
    """Single-pass Oracle-calibrated wall prior for dead-isolated tiles (m=0.18, terminal x0.65).

    Applied once per tile (guarded by evidence tag) to prevent multi-iteration overconfidence
    when `build_decision_snapshot` upgrades from `standard` to `deep` budget, while preserving
    swap-three floors and global slot conservation.
    """
    wall_n = _wall_count(public)
    if wall_n <= 0 or len(locations) < 27:
        return locations
    swap_floors = compute_swap_floors_by_slot(public)
    free_counts = [0] * 27
    for loc in locations:
        fixed_sum = sum(min(loc.unresolved_count, vec[loc.tile_index]) for vec in swap_floors.values())
        free_counts[loc.tile_index] = max(0, loc.unresolved_count - fixed_sum)

    targets = _slot_targets(public)
    total_target = sum(targets.values())
    if total_target <= 0.0:
        return locations
    base_wall_share = targets["wall"] / total_target

    updated = list(locations)
    pinned: set[int] = set()
    changed = False
    for i, loc in enumerate(locations):
        if loc.unresolved_count <= 0:
            continue
        fixed_sum = sum(min(loc.unresolved_count, vec[loc.tile_index]) for vec in swap_floors.values())
        if fixed_sum > 0:
            continue
        if not _is_dead_isolated_tile(free_counts, loc.tile_index):
            continue
        if "dead_isolated_wall_prior" in loc.evidence:
            pinned.add(loc.tile_index)
            continue
        pw = max(0.0, min(1.0, float(loc.probabilities.get("wall", 0.0))))
        is_terminal = (loc.tile_index % 9) in (0, 8)
        mm = 0.18 * (0.65 if is_terminal else 1.0)
        w = max(pw, base_wall_share)
        opp_raw = {
            slot: max(0.0, float(loc.probabilities.get(slot, 0.0))) * mm
            for slot in ("next", "across", "previous")
        }
        opp_sum = sum(opp_raw.values())
        denom = w + opp_sum
        if denom <= 1e-12:
            continue
        probs = {
            "wall": w / denom,
            "next": opp_raw["next"] / denom,
            "across": opp_raw["across"] / denom,
            "previous": opp_raw["previous"] / denom,
        }
        updated[i] = replace(
            loc,
            probabilities=probs,
            evidence=tuple(dict.fromkeys(loc.evidence + ("dead_isolated_wall_prior",))),
        )
        pinned.add(loc.tile_index)
        changed = True

    if not changed:
        return locations

    unresolved_total = sum(item.unresolved_count for item in updated)
    scaled_targets = {k: v * unresolved_total / total_target for k, v in targets.items()}
    pinned_wall_mass = sum(
        item.unresolved_count * item.probabilities.get("wall", 0.0)
        for item in updated
        if item.tile_index in pinned
    )
    if pinned_wall_mass <= scaled_targets["wall"] * 0.90:
        return _project_slot_totals(
            public,
            tuple(updated),
            swap_floors=swap_floors,
            pinned_indices=pinned,
        )
    return _project_slot_totals(public, tuple(updated), swap_floors=swap_floors)


def _project_slot_totals(
    public: PublicGameState,
    locations: tuple[TileLocationBelief, ...],
    *,
    swap_floors: Mapping[str, tuple[int, ...]] | None = None,
    pinned_indices: set[int] | None = None,
) -> tuple[TileLocationBelief, ...]:
    target = _slot_targets(public)
    unresolved_total = sum(item.unresolved_count for item in locations)
    target_total = sum(target.values())
    if unresolved_total <= 0 or target_total <= 0:
        return locations
    target = {key: value * unresolved_total / target_total for key, value in target.items()}
    floors = swap_floors or {}
    pinned = pinned_indices or set()
    if pinned:
        pinned_mass = {
            slot: sum(
                item.unresolved_count * item.probabilities.get(slot, 0.0)
                for item in locations
                if item.tile_index in pinned
            )
            for slot in LOCATION_ORDER
        }
        rem_target = {slot: max(0.0, target[slot] - pinned_mass[slot]) for slot in LOCATION_ORDER}
    else:
        rem_target = target
    projected = list(locations)
    for _ in range(12):
        current = {
            slot: sum(
                item.unresolved_count * item.probabilities.get(slot, 0.0)
                for item in projected
                if item.tile_index not in pinned
            )
            for slot in LOCATION_ORDER
        }
        if max(abs(current[slot] - rem_target[slot]) for slot in LOCATION_ORDER) < 1e-3:
            break
        for index, item in enumerate(projected):
            if item.unresolved_count <= 0 or item.tile_index in pinned:
                continue
            fixed = {
                slot: min(item.unresolved_count, vec[item.tile_index])
                for slot, vec in floors.items()
                if vec[item.tile_index] > 0
            }
            fixed_sum = min(item.unresolved_count, sum(fixed.values()))
            free_unres = max(0, item.unresolved_count - fixed_sum)
            scaled = {
                slot: item.probabilities.get(slot, 0.0) * (rem_target[slot] / current[slot] if current[slot] > 1e-9 else 1.0)
                for slot in LOCATION_ORDER
            }
            norm = _normalize(scaled)
            if fixed_sum > 0:
                probs = {
                    slot: (fixed.get(slot, 0) + free_unres * norm[slot]) / item.unresolved_count
                    for slot in LOCATION_ORDER
                }
            else:
                probs = norm
            projected[index] = replace(item, probabilities=probs)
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
