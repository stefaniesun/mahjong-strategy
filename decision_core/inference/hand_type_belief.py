from __future__ import annotations

from dataclasses import dataclass
from math import exp

from decision_core.inference.hand_structure import HandStructureBelief
from decision_core.inference.suit_pressure import SuitPressureTable
from decision_core.inference.wait_belief import OpponentWaitBelief
from decision_core.types import PublicGameState
from engine.tiles import SUITS


@dataclass(frozen=True, slots=True)
class HandTypeBelief:
    player_id: int
    relative_position: int
    pure_suit: tuple[float, float, float]
    seven_pairs: float
    all_triplets: float
    ordinary_fast_win: float
    expected_fan: float
    completion_probability: float
    completion_before_wall_probability: float
    confidence: float

    def to_dict(self) -> dict:
        return {
            "player_id": self.player_id,
            "relative_position": self.relative_position,
            "pure_suit": list(self.pure_suit),
            "seven_pairs": self.seven_pairs,
            "all_triplets": self.all_triplets,
            "ordinary_fast_win": self.ordinary_fast_win,
            "expected_fan": self.expected_fan,
            "completion_probability": self.completion_probability,
            "completion_before_wall_probability": self.completion_before_wall_probability,
            "confidence": self.confidence,
        }


def infer_hand_type_beliefs(
    public: PublicGameState,
    structures: tuple[HandStructureBelief, ...],
    waits: tuple[OpponentWaitBelief, ...],
    suit_pressure: SuitPressureTable,
) -> tuple[HandTypeBelief, ...]:
    structures_by_player = {item.player_id: item for item in structures}
    waits_by_player = {item.player_id: item for item in waits}
    result: list[HandTypeBelief] = []
    for player in public.players:
        if player.relative_position == 0 or bool(player.won.value):
            continue
        structure = structures_by_player[player.player_id]
        wait = waits_by_player[player.player_id]
        melds = player.melds.value or ()
        fixed_suits = {t[-1] for meld in melds for t in meld.tiles}
        concealed = int(player.concealed_count.value or 0) if player.concealed_count.value is not None else 0
        pure_probs: list[float] = []
        for index, suit in enumerate(SUITS):
            sp = suit_pressure.get(suit.value)
            fp = sp.flush_pressure_by_player[player.player_id]
            if (
                player.void_suit.value == suit.value
                or fixed_suits - {suit.value}
                or (concealed > 0 and sp.remaining_count < concealed)
                or fp <= 0.0
            ):
                pure_probs.append(0.0)
            else:
                # Combine normalized suit share with sharp mid-game flush pressure so clear
                # multi-signal flushes (melds + non-void dumping + tedashi mids) stand out cleanly.
                combined = 0.35 * structure.suit_distribution[index] + 0.65 * fp
                if fp >= 0.72 and structure.suit_distribution[index] >= 0.60:
                    combined = max(combined, fp * 0.96)
                pure_probs.append(max(0.0, min(0.96, combined)))
        pure_suit = tuple(pure_probs)
        seven_pairs = 0.0 if melds else max(0.0, min(0.85, structure.pair_probability * 0.75))
        all_triplets = max(0.0, min(0.85, structure.triplet_probability * 0.8))
        ordinary = max(0.0, min(0.95, structure.sequence_probability * 0.7 + structure.isolated_probability * 0.1))
        expected_fan = min(4.0, sum(pure_suit) * 2.0 + seven_pairs * 2.0 + all_triplets)
        wall_count = max(0, int(public.wall_count.value or 0))
        # More remaining wall tiles -> strictly higher chance of completing before wall exhaustion.
        wall_rem_factor = 0.0 if wall_count == 0 else min(0.98, 1.0 - exp(-wall_count / 24.0))
        completion = wait.tenpai_probability * max(0.05, min(0.98, 0.25 + 0.75 * wall_rem_factor))
        before_wall = min(1.0, wait.tenpai_probability * wall_rem_factor)
        result.append(
            HandTypeBelief(
                player_id=player.player_id,
                relative_position=player.relative_position,
                pure_suit=pure_suit,
                seven_pairs=seven_pairs,
                all_triplets=all_triplets,
                ordinary_fast_win=ordinary,
                expected_fan=expected_fan,
                completion_probability=completion,
                completion_before_wall_probability=before_wall,
                confidence=min(structure.confidence, wait.confidence),
            )
        )
    return tuple(result)
