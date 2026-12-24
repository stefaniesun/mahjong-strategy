from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from decision_core.candidates import CandidateTable
from decision_core.inference.tile_location import TileLocationBelief
from decision_core.inference.wait_belief import OpponentWaitBelief
from decision_core.types import PublicGameState
from engine.tiles import Tile, tile_to_str


@dataclass(frozen=True, slots=True)
class EndgameAnalysis:
    """Shared endgame risk summary derived from public beliefs."""

    wall_count: int
    wall_horizon: float
    likely_tenpai_opponents: float
    max_wait_tile_risk: float
    multi_ron_risk: float
    last_tile_pressure: float
    deep_analysis_required: bool
    risk_by_tile: tuple[float, ...]
    chain_depth: int
    confidence: float

    def __post_init__(self) -> None:
        if len(self.risk_by_tile) != 27:
            raise ValueError("endgame risk_by_tile must contain 27 tiles")
        if any(not 0.0 <= value <= 1.0 for value in self.risk_by_tile):
            raise ValueError("endgame tile risks must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "wall_count": self.wall_count,
            "wall_horizon": self.wall_horizon,
            "likely_tenpai_opponents": self.likely_tenpai_opponents,
            "max_wait_tile_risk": self.max_wait_tile_risk,
            "multi_ron_risk": self.multi_ron_risk,
            "last_tile_pressure": self.last_tile_pressure,
            "deep_analysis_required": self.deep_analysis_required,
            "risk_by_tile": list(self.risk_by_tile),
            "risk_by_tile_named": {
                tile_to_str(Tile.from_index(index)): value
                for index, value in enumerate(self.risk_by_tile)
            },
            "chain_depth": self.chain_depth,
            "confidence": self.confidence,
        }


def analyze_endgame(
    public: PublicGameState,
    *,
    waits: tuple[OpponentWaitBelief, ...],
    tile_locations: tuple[TileLocationBelief, ...],
    candidates: CandidateTable | None = None,
    chain_depth: int = 0,
    confidence: float = 0.0,
) -> EndgameAnalysis:
    wall_count = max(0, int(public.wall_count.value or 0))
    wall_horizon = max(0.0, min(1.0, 1.0 - wall_count / 108.0))
    tenpai = sum(max(0.0, min(1.0, wait.tenpai_probability)) for wait in waits)
    risk_by_tile = [0.0] * 27
    for index in range(27):
        independent_survival = 1.0
        for wait in waits:
            probability = max(0.0, min(1.0, wait.tile_probabilities[index]))
            independent_survival *= 1.0 - probability
        location = next((item for item in tile_locations if item.tile_index == index), None)
        wall_probability = location.probabilities.get("wall", 0.0) if location is not None else 0.0
        risk_by_tile[index] = max(0.0, min(1.0, (1.0 - independent_survival) * (0.65 + 0.35 * wall_probability)))
    max_wait_risk = max(risk_by_tile, default=0.0)
    multi_ron_risk = max(
        (
            candidate.defense.multi_ron_probability or 0.0
            for candidate in (candidates.candidates if candidates is not None else ())
        ),
        default=0.0,
    )
    last_tile_pressure = max(0.0, min(1.0, wall_horizon * (0.45 + 0.2 * tenpai)))
    deep_required = wall_count <= 36 and (tenpai >= 1.0 or max_wait_risk >= 0.25)
    return EndgameAnalysis(
        wall_count=wall_count,
        wall_horizon=wall_horizon,
        likely_tenpai_opponents=min(3.0, tenpai),
        max_wait_tile_risk=max_wait_risk,
        multi_ron_risk=max(0.0, min(1.0, multi_ron_risk)),
        last_tile_pressure=last_tile_pressure,
        deep_analysis_required=deep_required,
        risk_by_tile=tuple(risk_by_tile),
        chain_depth=max(0, chain_depth),
        confidence=max(0.0, min(1.0, confidence)),
    )
