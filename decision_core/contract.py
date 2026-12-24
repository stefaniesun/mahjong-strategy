from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from engine.tiles import Tile, tile_to_str


_SOURCES = frozenset({"fact", "derived", "belief", "action"})
_VISIBILITIES = frozenset({"public", "own_private", "estimated", "learned"})
_MISSING_POLICIES = frozenset({"unknown_flag", "zero_with_flag", "omit"})


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """Semantic metadata for one extensible feature group.

    A feature group may be structured and variable-sized. ``shape=None`` is
    intentional for records such as candidate actions. Tensor projections are
    responsible for choosing a fixed representation while retaining this
    semantic contract.
    """

    name: str
    dtype: str
    shape: tuple[int, ...] | None
    source: str
    visibility: str
    missing_policy: str
    description: str = ""
    minimum: float | None = None
    maximum: float | None = None
    dependencies: tuple[str, ...] = ()
    action_kinds: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("feature name must be non-empty")
        if self.source not in _SOURCES:
            raise ValueError(f"unsupported feature source: {self.source!r}")
        if self.visibility not in _VISIBILITIES:
            raise ValueError(f"unsupported visibility: {self.visibility!r}")
        if self.missing_policy not in _MISSING_POLICIES:
            raise ValueError(f"unsupported missing policy: {self.missing_policy!r}")
        if self.shape is not None and any(int(d) < 0 for d in self.shape):
            raise ValueError("feature shape dimensions must be non-negative")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("minimum must not exceed maximum")
        if any(not dependency for dependency in self.dependencies):
            raise ValueError("feature dependencies must be non-empty names")
        if any(not kind for kind in self.action_kinds):
            raise ValueError("feature action kinds must be non-empty names")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "shape": None if self.shape is None else list(self.shape),
            "source": self.source,
            "visibility": self.visibility,
            "missing_policy": self.missing_policy,
            "description": self.description,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "dependencies": list(self.dependencies),
            "action_kinds": list(self.action_kinds),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FeatureSpec":
        shape = data.get("shape")
        return cls(
            name=str(data["name"]),
            dtype=str(data["dtype"]),
            shape=None if shape is None else tuple(int(item) for item in shape),
            source=str(data["source"]),
            visibility=str(data["visibility"]),
            missing_policy=str(data["missing_policy"]),
            description=str(data.get("description", "")),
            minimum=None if data.get("minimum") is None else float(data["minimum"]),
            maximum=None if data.get("maximum") is None else float(data["maximum"]),
            dependencies=tuple(str(item) for item in data.get("dependencies", ())),
            action_kinds=tuple(str(item) for item in data.get("action_kinds", ())),
        )


@dataclass(frozen=True, slots=True)
class FeatureRegistry:
    """Ordered feature groups with additive, versioned extension semantics."""

    specs: tuple[FeatureSpec, ...]

    def __post_init__(self) -> None:
        names = [spec.name for spec in self.specs]
        if len(names) != len(set(names)):
            raise ValueError("duplicate feature name in registry")

    def get(self, name: str) -> FeatureSpec:
        for spec in self.specs:
            if spec.name == name:
                return spec
        raise KeyError(name)

    def names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.specs)

    def to_list(self) -> list[dict[str, Any]]:
        return [spec.to_dict() for spec in self.specs]

    @classmethod
    def from_list(cls, data: Iterable[Mapping[str, Any]]) -> "FeatureRegistry":
        return cls(tuple(FeatureSpec.from_dict(item) for item in data))

    def extend(self, specs: Iterable[FeatureSpec]) -> "FeatureRegistry":
        """Return an additive registry without mutating the existing contract."""
        return FeatureRegistry(self.specs + tuple(specs))


@dataclass(frozen=True, slots=True)
class DecisionContract:
    """Stable semantic boundary shared by policies, training and inference."""

    version: str
    tile_order: tuple[str, ...]
    relative_seat_order: tuple[str, ...]
    action_space_version: str
    action_space_size: int
    rules_version: str
    registry: FeatureRegistry

    def __post_init__(self) -> None:
        if not self.version:
            raise ValueError("contract version must be non-empty")
        if len(self.tile_order) != 27 or len(set(self.tile_order)) != 27:
            raise ValueError("contract must contain exactly 27 unique tiles")
        if self.relative_seat_order != ("self", "next", "across", "previous"):
            raise ValueError("relative seat order is part of the contract")
        if self.action_space_size <= 0:
            raise ValueError("action space size must be positive")
        if not self.action_space_version:
            raise ValueError("action space version must be non-empty")
        if not self.rules_version:
            raise ValueError("rules version must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "tile_order": list(self.tile_order),
            "relative_seat_order": list(self.relative_seat_order),
            "action_space_version": self.action_space_version,
            "action_space_size": self.action_space_size,
            "rules_version": self.rules_version,
            "registry": self.registry.to_list(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DecisionContract":
        return cls(
            version=str(data["version"]),
            tile_order=tuple(str(item) for item in data["tile_order"]),
            relative_seat_order=tuple(str(item) for item in data["relative_seat_order"]),
            action_space_version=str(data["action_space_version"]),
            action_space_size=int(data["action_space_size"]),
            rules_version=str(data["rules_version"]),
            registry=FeatureRegistry.from_list(data["registry"]),
        )

    @property
    def schema_digest(self) -> str:
        payload = json.dumps(self.to_dict(), ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def extend(self, *, version: str, specs: Iterable[FeatureSpec]) -> "DecisionContract":
        """Create a new version with additive feature groups.

        Existing specs retain their exact semantics. A caller must choose the
        new version explicitly so checkpoints cannot silently cross contracts.
        """
        if not version or version == self.version:
            raise ValueError("an additive extension requires a new contract version")
        return DecisionContract(
            version=version,
            tile_order=self.tile_order,
            relative_seat_order=self.relative_seat_order,
            action_space_version=self.action_space_version,
            action_space_size=self.action_space_size,
            rules_version=self.rules_version,
            registry=self.registry.extend(specs),
        )

    def is_compatible_with(self, provided: "DecisionContract") -> bool:
        """Return whether this consumer contract can read ``provided`` data.

        Additive feature groups are compatible. Tile order, seat order, action
        ids, rules semantics, and every feature spec required by this contract
        must remain identical. Model loaders should use this check instead of
        comparing only a human-readable version string.
        """

        if self.tile_order != provided.tile_order:
            return False
        if self.relative_seat_order != provided.relative_seat_order:
            return False
        if self.action_space_version != provided.action_space_version:
            return False
        if self.action_space_size != provided.action_space_size:
            return False
        if self.rules_version != provided.rules_version:
            return False
        for spec in self.registry.specs:
            try:
                if provided.registry.get(spec.name) != spec:
                    return False
            except KeyError:
                return False
        return True

    def assert_compatible_with(self, provided: "DecisionContract") -> None:
        if not self.is_compatible_with(provided):
            raise ValueError(
                f"decision contract {provided.version!r} is incompatible with "
                f"consumer contract {self.version!r}"
            )


def decision_contract_v1() -> DecisionContract:
    """Return the initial extensible semantic contract.

    New feature groups are added with a new contract version or an explicitly
    compatible registry extension. Existing field meanings never change.
    """

    tile_order = tuple(tile_to_str(Tile.from_index(index)) for index in range(27))
    specs = (
        FeatureSpec(
            name="public.game_context",
            dtype="structured",
            shape=None,
            source="fact",
            visibility="public",
            missing_policy="unknown_flag",
            description="Phase, wall, active players, scores, pending actions, and rule context.",
        ),
        FeatureSpec(
            name="public.tile_visibility",
            dtype="structured",
            shape=(27,),
            source="fact",
            visibility="public",
            missing_policy="unknown_flag",
            description="Known tile counts and public location evidence.",
            minimum=0.0,
            maximum=4.0,
        ),
        FeatureSpec(
            name="derived.own_hand_structure",
            dtype="structured",
            shape=None,
            source="derived",
            visibility="own_private",
            missing_policy="unknown_flag",
            description="Own shanten, waits, blocks, suit shape, and pattern paths.",
        ),
        FeatureSpec(
            name="derived.own_hand_type",
            dtype="structured",
            shape=None,
            source="derived",
            visibility="own_private",
            missing_policy="unknown_flag",
            description="Own big-hand route probabilities and completion estimates.",
            dependencies=("derived.own_hand_structure", "derived.suit_pressure"),
        ),
        FeatureSpec(
            name="derived.suit_pressure",
            dtype="structured",
            shape=(3,),
            source="derived",
            visibility="public",
            missing_policy="unknown_flag",
            description="Dingque-aware table pressure for Wan, Tiao, and Bing.",
        ),
        FeatureSpec(
            name="derived.opponent_discard_evidence",
            dtype="structured",
            shape=None,
            source="derived",
            visibility="public",
            missing_policy="unknown_flag",
            description="Time-bucketed discard, tile release, tedashi, tsumogiri, and wait-change evidence.",
            dependencies=("public.game_context", "public.tile_visibility"),
        ),
        FeatureSpec(
            name="belief.tile_location",
            dtype="structured",
            shape=(27, 4),
            source="belief",
            visibility="estimated",
            missing_policy="unknown_flag",
            description="Posterior locations for unresolved tiles.",
            minimum=0.0,
            maximum=1.0,
            dependencies=("public.tile_visibility",),
        ),
        FeatureSpec(
            name="belief.opponent_hand_structure",
            dtype="structured",
            shape=None,
            source="belief",
            visibility="estimated",
            missing_policy="unknown_flag",
            description="Opponent suit, pair, block, and hand-type structure candidates.",
            dependencies=("public.game_context", "public.tile_visibility", "derived.suit_pressure"),
        ),
        FeatureSpec(
            name="belief.opponent_wait",
            dtype="structured",
            shape=None,
            source="belief",
            visibility="estimated",
            missing_policy="unknown_flag",
            description="Tenpai, wait, and wait-change distributions per opponent.",
            minimum=0.0,
            maximum=1.0,
            dependencies=("belief.opponent_hand_structure",),
        ),
        FeatureSpec(
            name="belief.opponent_hand_type",
            dtype="structured",
            shape=None,
            source="belief",
            visibility="estimated",
            missing_policy="unknown_flag",
            description="Big-hand type, completion, and expected-score probabilities.",
            minimum=0.0,
            maximum=1.0,
            dependencies=("belief.opponent_hand_structure", "belief.tile_location"),
        ),
        FeatureSpec(
            name="belief.inference_provenance",
            dtype="structured",
            shape=None,
            source="belief",
            visibility="estimated",
            missing_policy="unknown_flag",
            description="Inference method, chain depth, budget, confidence, and evidence references.",
            dependencies=("belief.tile_location", "belief.opponent_wait", "belief.opponent_hand_type"),
        ),
        FeatureSpec(
            name="belief.opponent_hand_candidates",
            dtype="structured",
            shape=None,
            source="belief",
            visibility="estimated",
            missing_policy="unknown_flag",
            description="Bounded public-evidence-compatible hidden-hand hypotheses with probabilities.",
            dependencies=("belief.tile_location", "belief.opponent_hand_structure", "belief.inference_provenance"),
        ),
        FeatureSpec(
            name="derived.strategy_context",
            dtype="structured",
            shape=None,
            source="derived",
            visibility="public",
            missing_policy="unknown_flag",
            description="Attack, defense, score pressure, and endgame pressure components.",
            dependencies=("derived.suit_pressure", "belief.opponent_wait", "belief.opponent_hand_type"),
        ),
        FeatureSpec(
            name="derived.endgame_analysis",
            dtype="structured",
            shape=None,
            source="derived",
            visibility="public",
            missing_policy="unknown_flag",
            description="Wall horizon, tile risk, multi-ron risk, and deep-analysis trigger.",
            dependencies=("belief.opponent_wait", "belief.tile_location", "action.candidate_consequences"),
        ),
        FeatureSpec(
            name="derived.big_hand_assist",
            dtype="structured",
            shape=None,
            source="derived",
            visibility="own_private",
            missing_policy="unknown_flag",
            description="Transparent big-hand route comparison and recommended action ids.",
            dependencies=("derived.own_hand_type", "derived.strategy_context", "derived.endgame_analysis"),
        ),
        FeatureSpec(
            name="action.candidate_consequences",
            dtype="structured",
            shape=None,
            source="action",
            visibility="public",
            missing_policy="unknown_flag",
            description="Per-legal-action hand, defense, score, and future consequences.",
            dependencies=("derived.own_hand_structure", "belief.opponent_wait", "derived.strategy_context"),
        ),
        FeatureSpec(
            name="action.decision_importance",
            dtype="structured",
            shape=None,
            source="action",
            visibility="public",
            missing_policy="unknown_flag",
            description="Criticality and value-spread metadata for training and review.",
            dependencies=("action.candidate_consequences",),
        ),
    )
    return DecisionContract(
        version="decision.v1",
        tile_order=tile_order,
        relative_seat_order=("self", "next", "across", "previous"),
        action_space_version="engine.action_space.v1",
        action_space_size=637,
        rules_version="rules.config.v1",
        registry=FeatureRegistry(specs),
    )
