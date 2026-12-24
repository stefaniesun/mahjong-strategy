"""Opening alternatives evaluated from the same public snapshot as discards."""

from __future__ import annotations

from decision_core.inference.own_hand import observed_hand
from decision_core.types import DecisionSnapshot
from engine.tiles import Suit, parse_tile
from state.hand_analysis import shanten, useful_tiles


def compare_openings(snapshot: DecisionSnapshot) -> list[dict[str, int]]:
    """Compare retained shape, without guessing the incoming three tiles."""
    public = snapshot.public
    if public.phase.value not in {"swap_three", "declare_void"}:
        return []
    own = next(p for p in public.players if p.relative_position == 0)
    if own.concealed_hand.value is None:
        return []
    rows = []
    for candidate in snapshot.candidates["table"].candidates:
        action = candidate.action
        trial = observed_hand(own)
        if candidate.kind == "swap_three":
            for code in action["tiles"]:
                trial.remove(parse_tile(code))
            suit = Suit(action["tiles"][0][-1])
            void = None
        elif candidate.kind == "declare_void":
            suit = void = Suit(action["suit"])
        else:
            continue
        rows.append({
            "action_id": candidate.action_id,
            "retained_shanten": shanten(trial, void),
            "same_suit_left": sum(t.suit == suit for t in trial.tiles()),
            "useful_kinds": len(useful_tiles(trial, void)),
        })
    return sorted(rows, key=lambda r: (
        r["retained_shanten"], r["same_suit_left"], -r["useful_kinds"], r["action_id"]
    ))
