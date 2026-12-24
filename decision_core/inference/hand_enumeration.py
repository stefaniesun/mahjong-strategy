from __future__ import annotations

from dataclasses import dataclass
from math import exp, log
from typing import Any

from decision_core.inference.hand_structure import HandStructureBelief
from decision_core.inference.opponent_evidence import OpponentDiscardEvidence
from decision_core.inference.tile_location import LOCATION_ORDER, TileLocationBelief
from decision_core.types import PublicGameState
from engine.tiles import SUITS, Tile, tile_to_str


@dataclass(frozen=True, slots=True)
class HiddenHandCandidate:
    """One public-evidence-compatible opponent hand hypothesis.

    ``tile_counts`` is a count vector rather than a concealed hand reveal. It
    represents a candidate used for marginalization and carries its own
    posterior weight and evidence trail.
    """

    player_id: int
    relative_position: int
    pattern: str
    tile_counts: tuple[int, ...]
    probability: float
    score: float
    evidence: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.tile_counts) != 27:
            raise ValueError("hidden hand candidate must contain 27 tile counts")
        if any(count < 0 or count > 4 for count in self.tile_counts):
            raise ValueError("hidden hand candidate counts must be in [0, 4]")
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("hidden hand candidate probability must be in [0, 1]")

    @property
    def tile_total(self) -> int:
        return sum(self.tile_counts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "player_id": self.player_id,
            "relative_position": self.relative_position,
            "pattern": self.pattern,
            "tiles": [
                tile_to_str(Tile.from_index(index))
                for index, count in enumerate(self.tile_counts)
                for _ in range(count)
            ],
            "tile_counts": list(self.tile_counts),
            "probability": self.probability,
            "score": self.score,
            "evidence": list(self.evidence),
        }


def enumerate_hidden_hand_candidates(
    public: PublicGameState,
    structure: HandStructureBelief,
    tile_locations: tuple[TileLocationBelief, ...],
    evidence: OpponentDiscardEvidence | None = None,
    *,
    max_candidates: int = 12,
) -> tuple[HiddenHandCandidate, ...]:
    """Build bounded hidden-hand hypotheses from public constraints.

    The generator uses only tile availability, dingque, suit structure, wait
    priors, meld count, and discard evidence. It never reads the engine's
    concealed opponent hand. Candidates are deterministic for a fixed public
    snapshot and are intended for marginalization, not direct disclosure.
    """

    if max_candidates <= 0:
        return ()
    player = next(
        (item for item in public.players if item.player_id == structure.player_id),
        None,
    )
    if player is None or player.relative_position == 0:
        return ()
    hand_size = max(0, int(structure.concealed_count))
    if hand_size == 0:
        return ()
    available = tuple(max(0, min(4, item.unresolved_count)) for item in tile_locations)
    location_map = {item.tile_index: item for item in tile_locations}
    river = set(player.river.value or ())
    tile_scores = [
        _tile_score(
            public,
            structure,
            index,
            location_map.get(index),
            river,
            evidence,
        )
        for index in range(27)
    ]
    candidates: list[tuple[str, tuple[int, ...], float, tuple[str, ...]]] = []
    paths = tuple(structure.structure_paths) or ("standard_shape_candidate",)
    for path in paths:
        if path.startswith("pure_suit_"):
            suit = path.rsplit("_", 1)[-1]
            counts = _greedy_counts(hand_size, tile_scores, available, suit=suit, pair_mode=False)
        elif path == "seven_pairs_candidate":
            counts = _pair_counts(hand_size, tile_scores, available)
        elif path == "all_triplets_candidate":
            counts = _triplet_counts(hand_size, tile_scores, available)
        else:
            counts = _greedy_counts(hand_size, tile_scores, available, suit=None, pair_mode=False)
        if counts is not None:
            candidates.append(
                (
                    path,
                    counts,
                    _candidate_score(counts, tile_scores),
                    ("public tile availability", "dingque", "discard likelihood", path),
                )
            )

    # Always keep one standard fallback so a high-confidence pattern prior
    # cannot remove the ordinary hand route entirely.
    fallback = _greedy_counts(hand_size, tile_scores, available, suit=None, pair_mode=False)
    if fallback is not None and not any(path == "standard_shape_candidate" for path, *_ in candidates):
        candidates.append(
            (
                "standard_shape_candidate",
                fallback,
                _candidate_score(fallback, tile_scores),
                ("public tile availability", "standard fallback"),
            )
        )
    candidates.sort(key=lambda item: (-item[2], item[0], item[1]))
    candidates = candidates[:max_candidates]
    probabilities = _softmax([item[2] for item in candidates])
    return tuple(
        HiddenHandCandidate(
            player_id=structure.player_id,
            relative_position=structure.relative_position,
            pattern=path,
            tile_counts=counts,
            probability=probabilities[index],
            score=score,
            evidence=evidence_items,
        )
        for index, (path, counts, score, evidence_items) in enumerate(candidates)
    )


def enumerate_all_hidden_hand_candidates(
    public: PublicGameState,
    structures: tuple[HandStructureBelief, ...],
    tile_locations: tuple[TileLocationBelief, ...],
    evidence: tuple[OpponentDiscardEvidence, ...] = (),
    *,
    max_candidates_per_player: int = 12,
) -> dict[int, tuple[HiddenHandCandidate, ...]]:
    evidence_by_player = {item.player_id: item for item in evidence}
    return {
        structure.player_id: enumerate_hidden_hand_candidates(
            public,
            structure,
            tile_locations,
            evidence_by_player.get(structure.player_id),
            max_candidates=max_candidates_per_player,
        )
        for structure in structures
    }


def expected_tile_counts(candidates: tuple[HiddenHandCandidate, ...]) -> tuple[float, ...]:
    if not candidates:
        return (0.0,) * 27
    result = [0.0] * 27
    total = sum(candidate.probability for candidate in candidates)
    denominator = total if total > 0.0 else 1.0
    for candidate in candidates:
        weight = candidate.probability / denominator
        for index, count in enumerate(candidate.tile_counts):
            result[index] += weight * count
    return tuple(result)


def _tile_score(
    public: PublicGameState,
    structure: HandStructureBelief,
    index: int,
    location: TileLocationBelief | None,
    river: set[str],
    evidence: OpponentDiscardEvidence | None,
) -> float:
    tile = Tile.from_index(index)
    suit_index = SUITS.index(tile.suit)
    score = max(0.01, structure.suit_distribution[suit_index])
    player = next(item for item in public.players if item.player_id == structure.player_id)
    if player.void_suit.value == tile.suit.value:
        score *= 0.08
    if tile_to_str(tile) in river:
        score *= 0.05
    if location is not None:
        score *= 0.35 + 0.65 * location.probabilities.get(_location_name(structure.relative_position), 0.0)
    if evidence is not None:
        score *= 0.55 + evidence.suit_retention_rates[suit_index]
    # Edge and honor-like boundary tiles receive a small structural bonus when
    # the candidate is not a pure-suit route. This stays below evidence terms.
    if tile.rank in {1, 9}:
        score *= 0.96
    return max(1e-6, score)


def _greedy_counts(
    hand_size: int,
    scores: list[float],
    available: tuple[int, ...],
    *,
    suit: str | None,
    pair_mode: bool,
) -> tuple[int, ...] | None:
    counts = [0] * 27
    candidates = [
        index
        for index in range(27)
        if suit is None or Tile.from_index(index).suit.value == suit
    ]
    candidates.sort(key=lambda index: (-scores[index], index))
    remaining = hand_size
    for index in candidates:
        cap = min(available[index], 2 if pair_mode else 4)
        take = min(cap, remaining)
        counts[index] = take
        remaining -= take
        if remaining == 0:
            break
    return tuple(counts) if remaining == 0 else None


def _pair_counts(hand_size: int, scores: list[float], available: tuple[int, ...]) -> tuple[int, ...] | None:
    counts = [0] * 27
    remaining = hand_size
    indices = sorted(range(27), key=lambda index: (-scores[index], index))
    for index in indices:
        if remaining == 1:
            if available[index] >= 1:
                counts[index] += 1
                return tuple(counts)
            continue
        if available[index] < 2:
            continue
        counts[index] = 2
        remaining -= 2
        if remaining <= 0:
            return tuple(counts)
    # A non-even concealed count cannot be represented as pure pairs. Fill the
    # final tile softly so the candidate remains usable as a structural prior.
    if remaining == 1:
        for index in indices:
            if counts[index] == 2 and available[index] >= 3:
                counts[index] = 3
                return tuple(counts)
    if remaining == -1:
        for index in indices:
            if counts[index] == 2 and available[index] >= 3:
                counts[index] = 3
                return tuple(counts)
    return None


def _triplet_counts(hand_size: int, scores: list[float], available: tuple[int, ...]) -> tuple[int, ...] | None:
    counts = [0] * 27
    remaining = hand_size
    indices = sorted(range(27), key=lambda index: (-scores[index], index))
    for index in indices:
        if available[index] < 3:
            continue
        take = min(3, remaining)
        counts[index] = take
        remaining -= take
        if remaining == 0:
            return tuple(counts)
    if remaining > 0:
        return _greedy_counts(hand_size, scores, available, suit=None, pair_mode=False)
    return tuple(counts)


def _candidate_score(counts: tuple[int, ...], scores: list[float]) -> float:
    selected = [scores[index] for index, count in enumerate(counts) for _ in range(count)]
    if not selected:
        return -100.0
    return sum(log(max(1e-6, score)) for score in selected) / len(selected)


def _softmax(scores: list[float]) -> list[float]:
    if not scores:
        return []
    maximum = max(scores)
    values = [exp(max(-40.0, min(40.0, score - maximum))) for score in scores]
    total = sum(values) or 1.0
    return [value / total for value in values]


def _location_name(relative_position: int) -> str:
    return {1: "next", 2: "across", 3: "previous"}.get(relative_position, "wall")
