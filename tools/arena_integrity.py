"""Check the identity of completed deals in arena reports and resume files."""
from __future__ import annotations

import math


def completed_deals(
    games: list[dict],
    *,
    seed_start: int,
    deals: int,
    rotate: bool,
    schedule: list[tuple[int, int, int, list[str]]] | None = None,
) -> set[int]:
    """Accept any subset of complete deals, in any order, but never partial rotations."""
    if type(seed_start) is not int or type(deals) is not int or deals <= 0:
        raise ValueError("missing or invalid seed_start/deals")
    seen: dict[int, set[int]] = {}
    layouts: dict[int, tuple[int, list[str]]] = {}
    rotations = 4 if rotate else 1
    for game in games:
        d, rot = game.get("deal_idx"), game.get("rot")
        if type(d) is not int or not 0 <= d < deals or game.get("seed") != seed_start + d:
            raise ValueError(f"deal {d}: seed or index does not match plan")
        dealer, lineup = game.get("dealer"), game.get("lineup")
        if game.get("finished") is not True or type(dealer) is not int or dealer not in range(4):
            raise ValueError(f"deal {d}: unfinished game or invalid dealer")
        if type(rot) is not int or not 0 <= rot < rotations or rot in seen.setdefault(d, set()):
            raise ValueError(f"deal {d}: missing, invalid or duplicate rotation {rot}")
        seen[d].add(rot)
        seats = game.get("seats")
        if not isinstance(lineup, list) or len(lineup) != 4 or not isinstance(seats, list) or len(seats) != 4:
            raise ValueError(f"deal {d}: expected four seats")
        for i, seat in enumerate(seats):
            if seat.get("seat") != i or seat.get("policy") != lineup[i]:
                raise ValueError(f"deal {d}: seats disagree with lineup")
            if not math.isfinite(seat.get("score", math.nan)) or type(seat.get("blowup")) is not bool:
                raise ValueError(f"deal {d}: missing or invalid score/blowup")
        base = lineup[rot:] + lineup[:rot]
        if layouts.setdefault(d, (dealer, base)) != (dealer, base):
            raise ValueError(f"deal {d}: inconsistent dealer or rotated lineup")
        if schedule is not None and schedule[d] != (d, game["seed"], dealer, base):
            raise ValueError(f"deal {d}: different schedule")
    if any(len(rots) != rotations for rots in seen.values()):
        raise ValueError("incomplete rotations")
    return set(seen)
