from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from decision_core.types import DecisionSnapshot


def project_structured(
    snapshot: DecisionSnapshot,
    *,
    groups: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Return a stable, JSON-compatible structured view for a model adapter.

    Group selection is additive. Unknown groups raise an error so a typo cannot
    silently train a model on an incomplete observation. The projection keeps
    the semantic objects nested instead of flattening new features into an
    implicit positional vector.
    """

    selected = tuple(groups) if groups is not None else (
        "public",
        "derived",
        "beliefs",
        "candidates",
        "metadata",
    )
    allowed = {"public", "derived", "beliefs", "candidates", "metadata"}
    unknown = set(selected) - allowed
    if unknown:
        raise KeyError(f"unknown structured projection groups: {sorted(unknown)}")

    result: dict[str, Any] = {
        "projection_version": "structured.v1",
        "contract_version": snapshot.contract.version,
        "contract_digest": snapshot.contract.schema_digest,
    }
    for group in selected:
        if group == "public":
            result[group] = snapshot.public.to_dict()
        elif group == "derived":
            result[group] = _jsonable(snapshot.derived)
        elif group == "beliefs":
            result[group] = _jsonable(snapshot.beliefs)
        elif group == "candidates":
            result[group] = _jsonable(snapshot.candidates)
        elif group == "metadata":
            result[group] = _jsonable(snapshot.metadata)
    return result


def _jsonable(value: Any) -> Any:
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _jsonable(value.to_dict())
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value
