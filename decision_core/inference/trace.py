from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class InferenceTrace:
    """Provenance for one inference pass."""

    method: str
    depth: int
    sample_count: int
    confidence: float
    evidence_references: tuple[str, ...] = ()
    budget: str = "standard"

    def __post_init__(self) -> None:
        if self.depth < 0:
            raise ValueError("inference depth must be non-negative")
        if self.sample_count < 0:
            raise ValueError("inference sample_count must be non-negative")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("inference confidence must be in [0, 1]")
        if not self.method:
            raise ValueError("inference method must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "depth": self.depth,
            "sample_count": self.sample_count,
            "confidence": self.confidence,
            "evidence_references": list(self.evidence_references),
            "budget": self.budget,
        }
