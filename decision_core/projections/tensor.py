from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from decision_core.candidates import ActionCandidate, CandidateTable
from decision_core.types import DecisionSnapshot, ObservationStatus
from engine.tiles import SUITS
from state.action_space import action_space_size


DEFAULT_CANDIDATE_FIELDS = (
    "present",
    "post_shanten",
    "useful_live_count",
    "keeps_ting",
    "safe_against_all",
    "max_dealin_probability",
    "multi_ron_probability",
    "wall_draw_probability",
    "kong_income_min",
    "kong_income_max",
    "terminal",
)


@dataclass(frozen=True, slots=True)
class TensorLayout:
    """A named fixed layout for one model family.

    The default layout is intentionally independent from the legacy S2
    encoder. A future model can define another layout while reading the same
    semantic snapshot and retaining the same feature names for auditability.
    """

    version: str = "tensor.v1"
    candidate_fields: tuple[str, ...] = DEFAULT_CANDIDATE_FIELDS

    @property
    def candidate_width(self) -> int:
        return len(self.candidate_fields)


@dataclass(frozen=True, slots=True)
class TensorProjection:
    layout_version: str
    contract_version: str
    contract_digest: str
    values: tuple[float, ...]
    feature_names: tuple[str, ...]
    legal_mask: tuple[bool, ...]

    @property
    def size(self) -> int:
        return len(self.values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layout_version": self.layout_version,
            "contract_version": self.contract_version,
            "contract_digest": self.contract_digest,
            "values": list(self.values),
            "feature_names": list(self.feature_names),
            "legal_mask": list(self.legal_mask),
        }


def project_tensor(
    snapshot: DecisionSnapshot,
    *,
    layout: TensorLayout | None = None,
) -> TensorProjection:
    """Project the shared snapshot into a deterministic numeric vector.

    Missing or estimated values retain explicit ``*.known``/``*.confidence``
    slots where they affect the layout. This keeps a new inference method from
    changing the meaning of an existing model input.
    """

    layout = layout or TensorLayout()
    if layout.candidate_width <= 0:
        raise ValueError("candidate_width must be positive")
    values: list[float] = []
    names: list[str] = []

    def append(name: str, value: float) -> None:
        names.append(name)
        values.append(float(value))

    public = snapshot.public
    phase = public.phase.value if public.phase.status is not ObservationStatus.UNKNOWN else None
    for phase_name in ("swap_three", "declare_void", "play", "finished"):
        append(f"public.phase.{phase_name}", 1.0 if phase == phase_name else 0.0)
    wall = _number(public.wall_count.value)
    append("public.wall_count.normalized", wall / 108.0)
    append("public.wall_count.known", _known(public.wall_count))
    active_players = sum(not bool(player.won.value) for player in public.players)
    append("public.active_players.normalized", active_players / 4.0)
    append("public.perspective_player", public.perspective_player / 3.0)

    own = next(player for player in public.players if player.relative_position == 0)
    own_counts = [0] * 27
    for tile_text in own.concealed_hand.value or ():
        index = _tile_index(tile_text)
        if index is not None:
            own_counts[index] += 1
    for index, count in enumerate(own_counts):
        append(f"own.hand_count.{index}", count / 4.0)

    pressure = snapshot.derived.get("suit_pressure")
    pressure_items = getattr(pressure, "suits", ())
    for index, suit in enumerate(SUITS):
        item = pressure_items[index] if index < len(pressure_items) else None
        for field in ("attack_value", "defense_value", "release_rate", "retention_rate"):
            append(f"derived.suit_pressure.{suit.value}.{field}", _number(getattr(item, field, None)))

    locations = snapshot.beliefs.get("tile_location", ())
    by_tile = {getattr(item, "tile_index", -1): item for item in locations}
    for index in range(27):
        item = by_tile.get(index)
        probabilities = getattr(item, "probabilities", {})
        for location in ("wall", "next", "across", "previous"):
            append(f"belief.tile_location.{index}.{location}", _number(probabilities.get(location)))

    candidates = snapshot.candidates.get("table")
    _append_candidate_features(candidates, layout, append)

    legal_mask = [False] * max(action_space_size(), snapshot.contract.action_space_size)
    if public.legal_actions.value is not None:
        for candidate in getattr(candidates, "candidates", ()):
            if 0 <= candidate.action_id < len(legal_mask):
                legal_mask[candidate.action_id] = bool(candidate.legal)
    if len(legal_mask) != snapshot.contract.action_space_size:
        legal_mask = legal_mask[: snapshot.contract.action_space_size]
        legal_mask.extend([False] * (snapshot.contract.action_space_size - len(legal_mask)))
    return TensorProjection(
        layout_version=layout.version,
        contract_version=snapshot.contract.version,
        contract_digest=snapshot.contract.schema_digest,
        values=tuple(values),
        feature_names=tuple(names),
        legal_mask=tuple(legal_mask),
    )


def _append_candidate_features(table: CandidateTable | None, layout: TensorLayout, append) -> None:
    by_id = {item.action_id: item for item in getattr(table, "candidates", ())}
    fields = layout.candidate_fields
    if not fields:
        raise ValueError("tensor candidate_fields must not be empty")
    size = table.action_space_size if table is not None else action_space_size()
    for action_id in range(size):
        candidate = by_id.get(action_id)
        for field in fields:
            append(
                f"action.candidate.{action_id}.{field}",
                _candidate_value(candidate, field),
            )


def _candidate_value(candidate: ActionCandidate | None, field: str) -> float:
    if candidate is None:
        return 0.0
    if field == "present":
        return 1.0
    if field == "post_shanten":
        value = candidate.hand_shape.post_shanten
        return 0.0 if value is None else max(-1.0, min(8.0, float(value))) / 8.0
    if field == "useful_live_count":
        return _number(candidate.hand_shape.useful_live_count) / 40.0
    if field == "keeps_ting":
        return float(bool(candidate.hand_shape.keeps_ting))
    if field == "safe_against_all":
        return float(bool(candidate.defense.safe_against_all))
    if field == "max_dealin_probability":
        return _number(candidate.defense.max_dealin_probability)
    if field == "multi_ron_probability":
        return _number(candidate.defense.multi_ron_probability)
    if field == "wall_draw_probability":
        return _number(candidate.future.wall_draw_probability)
    if field == "kong_income_min":
        income = candidate.extensions.get("kong_income", {})
        return _number(income.get("min")) if isinstance(income, dict) else 0.0
    if field == "kong_income_max":
        income = candidate.extensions.get("kong_income", {})
        return _number(income.get("max")) if isinstance(income, dict) else 0.0
    if field == "terminal":
        return float(bool(candidate.extensions.get("terminal")))
    if field.startswith("extension."):
        value = candidate.extensions.get(field.removeprefix("extension."))
        return _number(value)
    return 0.0


def _known(value: Any) -> float:
    return 0.0 if getattr(value, "status", ObservationStatus.UNKNOWN) is ObservationStatus.UNKNOWN else 1.0


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _tile_index(tile_text: str) -> int | None:
    if not isinstance(tile_text, str) or len(tile_text) < 2:
        return None
    try:
        suit = next(index for index, item in enumerate(SUITS) if item.value == tile_text[-1])
        rank = int(tile_text[:-1])
    except (StopIteration, TypeError, ValueError):
        return None
    if not 1 <= rank <= 9:
        return None
    return suit * 9 + rank - 1
