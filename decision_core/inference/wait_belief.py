from __future__ import annotations

from dataclasses import dataclass
from math import exp

from decision_core.inference.hand_structure import HandStructureBelief
from decision_core.inference.opponent_evidence import OpponentDiscardEvidence
from decision_core.inference.tile_location import (
    RELATIVE_TO_SLOT,
    TileLocationBelief,
    compute_swap_floors_by_slot,
)
from decision_core.types import PublicGameState
from engine.tiles import SUITS, Tile, parse_tile, tile_to_str


@dataclass(frozen=True, slots=True)
class WaitPattern:
    waits: tuple[str, ...]
    probability: float
    evidence: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"waits": list(self.waits), "probability": self.probability, "evidence": list(self.evidence)}


@dataclass(frozen=True, slots=True)
class OpponentWaitBelief:
    player_id: int
    relative_position: int
    tenpai_probability: float
    changed_wait_probability: float
    tile_probabilities: tuple[float, ...]
    patterns: tuple[WaitPattern, ...]
    confidence: float

    def to_dict(self) -> dict:
        return {
            "player_id": self.player_id,
            "relative_position": self.relative_position,
            "tenpai_probability": self.tenpai_probability,
            "changed_wait_probability": self.changed_wait_probability,
            "tile_probabilities": list(self.tile_probabilities),
            "patterns": [pattern.to_dict() for pattern in self.patterns],
            "confidence": self.confidence,
        }


def _tile_shape_capacity(
    index: int,
    unresolved: tuple[int, ...],
    discard_counts: tuple[int, ...],
    meld_count: int,
    passed_indices: set[int] | frozenset[int] = frozenset(),
) -> float:
    """Compute geometric wait-shape capacity combining kabe (dead blockers) and suji.

    Every non-void tile can be waited on via up to three sequence shapes
    (low run, kanchan, high run) plus pair/shanpon/tanki.
    - Kabe (壁/绝张断顺): a sequence shape requiring a tile with unresolved == 0 is
      physically impossible and contributes 0.
    - Suji (经线 147/258/369): when an opponent has <3 melds and already discarded
      the ryanmen suji partner (r-3 or r+3), the corresponding two-sided run wait is
      strongly attenuated (never zeroed because wait-changes and non-ryanmen shapes exist).
    - Terminal passed-tile suji (M09-A, verified across 600 strong-table games / 19,371
      tenpai snapshots): for 1/9 terminals, 23->1/4 and 78->6/9 are the ONLY sequence waits,
      so passing 4 (or 6) without winning on the exact same hand (`passed_since_tedashi`)
      eliminates the terminal sequence wait (`0.30x`, true wait 8.2% vs 13.1% clean across
      all 3 independent 200-game batches; middle ranks 2..8 are intentionally excluded
      because non-ryanmen shapes and suit-selection confounders reverse 5->2/8 on OOS).
    - 3+ melds shift weight from sequence waits toward pair/tanki waits so suji fades naturally.
    """
    base = (index // 9) * 9
    rank = index % 9  # 0..8 for 1..9
    suji_active = meld_count < 3

    low_run = 0.0
    if rank >= 2 and unresolved[base + rank - 2] > 0 and unresolved[base + rank - 1] > 0:
        # rank == 2 (tile 3) is penchan 12->3; rank >= 3 (tiles 4..9) is ryanmen
        low_run = 0.55 if rank == 2 else 1.0
        if suji_active and rank >= 3:
            suji_partner = base + rank - 3
            if suji_partner < len(discard_counts) and discard_counts[suji_partner] > 0:
                low_run *= 0.25
            elif rank == 8 and suji_partner in passed_indices:
                low_run *= 0.30

    kanchan = 0.0
    if 1 <= rank <= 7 and unresolved[base + rank - 1] > 0 and unresolved[base + rank + 1] > 0:
        kanchan = 0.55

    high_run = 0.0
    if rank <= 6 and unresolved[base + rank + 1] > 0 and unresolved[base + rank + 2] > 0:
        # rank == 6 (tile 7) is penchan 89->7; rank <= 5 (tiles 1..6) is ryanmen
        high_run = 0.55 if rank == 6 else 1.0
        if suji_active and rank <= 5:
            suji_partner = base + rank + 3
            if suji_partner < len(discard_counts) and discard_counts[suji_partner] > 0:
                high_run *= 0.25
            elif rank == 0 and suji_partner in passed_indices:
                high_run *= 0.30

    run_cap = low_run + kanchan + high_run
    pair_cap = 1.15 if unresolved[index] >= 2 else 0.45
    if meld_count >= 3:
        return 0.25 * run_cap + 1.35 * pair_cap
    return run_cap + pair_cap


def _discard_neighbor_factors(
    discard_contexts: tuple,
    void_suit: str | None,
    meld_count: int,
) -> tuple[float, ...]:
    """Compute per-tile wait multipliers from early vs late non-void tedashi discards.

    Grounded in 400-game strong-table Oracle truth (within-suit normalized vs d>=4):
    - 4-meld tanki (金钩钓): latest non-void tedashi breaks the final 2-tile shape ->
      1.85x boost on d±1 and d±2.
    - Early non-void tedashi (1st–2nd non-void discard, "早打孤张"): opponent rarely holds
      or waits on immediate neighbors (empirical d±1 = 0.63x, d±2 = 0.84x).
    - Mid/late latest non-void tedashi (ordinal >= 2, "晚打靠张"): typically trims an
      excess tile from a connected shape or pair-adjacent block when entering/refining
      tenpai (empirical d±1 = 1.23x, d±2 = 1.22x).
    """
    factors = [1.0] * 27
    if not discard_contexts:
        return tuple(factors)
    nv_ctxs = [
        c for c in discard_contexts
        if void_suit is None or c.tile[-1] != void_suit
    ]
    if not nv_ctxs:
        return tuple(factors)

    tedashi_nv = [(nv_i, c) for nv_i, c in enumerate(nv_ctxs) if c.mode != "tsumogiri"]
    if meld_count >= 4:
        pivot = tedashi_nv[-1][1] if tedashi_nv else nv_ctxs[-1]
        base = (pivot.tile_index // 9) * 9
        pr = pivot.tile_index % 9
        for delta in (-2, -1, 1, 2):
            nr = pr + delta
            if 0 <= nr <= 8:
                factors[base + nr] = 1.85
        return tuple(factors)

    # Early isolated discards (nv_i <= 1, tedashi) attenuate immediate neighbor waits.
    for nv_i, ctx in tedashi_nv:
        if nv_i > 1:
            break
        base = (ctx.tile_index // 9) * 9
        pr = ctx.tile_index % 9
        for delta, mult in ((-1, 0.72), (1, 0.72), (-2, 0.88), (2, 0.88)):
            nr = pr + delta
            if 0 <= nr <= 8:
                factors[base + nr] *= mult

    # Latest non-void tedashi (when past the initial 2 early discards) boosts connected neighbors.
    if tedashi_nv and tedashi_nv[-1][0] >= 2:
        last_ctx = tedashi_nv[-1][1]
        base = (last_ctx.tile_index // 9) * 9
        pr = last_ctx.tile_index % 9
        for delta, mult in ((-1, 1.22), (1, 1.22), (-2, 1.20), (2, 1.20)):
            nr = pr + delta
            if 0 <= nr <= 8:
                factors[base + nr] *= mult

    return tuple(max(0.55, min(1.45, v)) for v in factors)


def _swap_floor_factors(
    floor: tuple[int, ...] | None,
    unresolved: tuple[int, ...],
    discard_counts: tuple[int, ...],
    meld_count: int,
) -> tuple[float, ...]:
    """Compute per-tile wait multipliers from known un-discarded swapped-out tiles (D32-A).

    Validated on 200 in-sample + 200 untouched OOS strong-table games (SwapRec Base Wait
    OOS ROC-AUC +0.0077, PR-AUC +0.0115; SwapRec Joint Wait OOS ROC-AUC +0.0058, PR-AUC +0.0086):
    - Known held copy (``floor[t] > 0``) activates pair/shanpon/tanki waits immediately
      (stronger at 1/9 terminals and >=3 melds: 1.50x vs 1.30x).
    - Exact 2-tile run shape in ``floor`` (``(r-2,r-1)``, ``(r-1,r+1)``, ``(r+1,r+2)``) on
      non-terminals gives 1.65x when ``meld_count < 3``.
    - 1-tile known run neighbors (``d±1`` and unblocked ``d±2``) form 2-sided/kanchan shapes
      with 1 unknown partner (1.32x/1.30x in middle ranks, half-strength at outer ranks).
    """
    if floor is None or not any(floor):
        return (1.0,) * 27
    factors = [1.0] * 27
    for index in range(27):
        if unresolved[index] <= 0 or (index < len(discard_counts) and discard_counts[index] > 0):
            continue
        base = (index // 9) * 9
        rank = index % 9
        if not any(floor[base + k] > 0 for k in range(9)):
            continue
        factor = 1.0
        if floor[index] > 0:
            factor = 1.50 if (rank in (0, 8) or meld_count >= 3) else 1.30
        elif meld_count < 3:
            has_low2 = rank >= 2 and floor[base + rank - 2] > 0 and floor[base + rank - 1] > 0
            has_kan2 = 1 <= rank <= 7 and floor[base + rank - 1] > 0 and floor[base + rank + 1] > 0
            has_high2 = rank <= 6 and floor[base + rank + 1] > 0 and floor[base + rank + 2] > 0
            if (has_low2 or has_kan2 or has_high2) and rank not in (0, 8):
                factor = 1.65
            else:
                adj1 = (rank >= 1 and floor[base + rank - 1] > 0) or (rank <= 7 and floor[base + rank + 1] > 0)
                adj2 = (
                    (rank >= 2 and floor[base + rank - 2] > 0 and unresolved[base + rank - 1] > 0)
                    or (rank <= 6 and floor[base + rank + 2] > 0 and unresolved[base + rank + 1] > 0)
                )
                if adj1:
                    factor = 1.32 if 2 <= rank <= 6 else 1.16
                elif adj2:
                    factor = 1.30 if 1 <= rank <= 7 else 1.15
        factors[index] = factor
    return tuple(factors)


def _estimate_tenpai_probability(
    river_evidence: OpponentDiscardEvidence,
    void_suit: str | None,
    meld_count: int,
    wall_count: int | None,
) -> float:
    """Calibrated logistic tenpai probability from public discard & meld progress.

    Validated on 200 in-sample + 200 untouched OOS strong-table games (full event_log:
    OOS ROC-AUC 0.8781, Brier 0.1305, ECE 0.0216):
    - Distinguishes void-clearing turns (`nv_cnt == 0`) from post-void shaping (`nv_cnt >= 1`).
    - P17-C early discard rank signal: cutting only outer/edge tiles (1/2/8/9) in the first
      2 non-void discards indicates a slower hand.
    - P22-A mid/late live-tile push & tsumogiri streak (when sequenced public events exist):
      pushing live tiles (`prior_visible_count == 0`) in the last 2 non-void discards at
      `nv_cnt >= 2, wall <= 44` raises tenpai likelihood (+0.28/tile), while dumping seen
      safe tiles (`prior_visible_count >= 2`) lowers it (-0.25/tile); trailing non-void
      tsumogiri streak adds +0.09/turn.
    """
    ctxs = river_evidence.discard_contexts
    if ctxs:
        nv_ctxs = [c for c in ctxs if void_suit is None or c.tile[-1] != void_suit]
        nv_cnt = len(nv_ctxs)
        void_cnt = len(ctxs) - nv_cnt
    else:
        nv_ctxs = []
        if void_suit is not None:
            v_idx = SUITS.index(next(s for s in SUITS if s.value == void_suit))
            void_cnt = river_evidence.suit_counts[v_idx]
            nv_cnt = max(0, river_evidence.discard_count - void_cnt)
        else:
            void_cnt = 0
            nv_cnt = river_evidence.discard_count

    post_void = 1.0 if nv_cnt > 0 else 0.0
    wall_prog = max(0.0, (36.0 - float(wall_count)) / 36.0) if wall_count is not None else 0.0
    first2 = nv_ctxs[:2]
    early_1289_only = float(
        bool(first2) and all((c.tile_index % 9) in (0, 1, 7, 8) for c in first2)
    )
    has_seq = any(c.sequence is not None for c in nv_ctxs)

    if has_seq:
        midlate = nv_cnt >= 2 and (wall_count is None or wall_count <= 44)
        recent2 = nv_ctxs[-2:] if midlate else ()
        rec2_live = sum(1 for c in recent2 if c.prior_visible_count == 0)
        rec2_seen2 = sum(1 for c in recent2 if c.prior_visible_count >= 2)
        tsu_streak = 0
        for c in reversed(nv_ctxs):
            if c.mode == "tsumogiri":
                tsu_streak += 1
            else:
                break
        z = (
            -5.52
            + 3.23 * post_void
            + 0.47 * min(10, nv_cnt)
            + 0.11 * min(6, void_cnt)
            + 0.32 * meld_count
            + (0.40 if meld_count >= 3 else 0.0)
            - 0.44 * wall_prog
            - 0.35 * early_1289_only
            + 0.28 * rec2_live
            - 0.25 * rec2_seen2
            + 0.09 * min(4, tsu_streak)
        )
    else:
        early_live_456 = float(
            any(
                c.mode != "tsumogiri"
                and (c.tile_index % 9) in (3, 4, 5)
                and c.prior_visible_count == 0
                for c in first2
            )
        )
        z = (
            -4.72
            + 2.82 * post_void
            + 0.48 * min(10, nv_cnt)
            + 0.08 * min(6, void_cnt)
            + 0.39 * meld_count
            + (0.25 if meld_count >= 3 else 0.0)
            - 0.53 * wall_prog
            + 0.04 * early_live_456
            - 0.40 * early_1289_only
        )
    prob = 1.0 / (1.0 + exp(-max(-20.0, min(20.0, z))))
    return max(0.01, min(0.96, prob))


def infer_wait_beliefs(
    public: PublicGameState,
    structures: tuple[HandStructureBelief, ...],
    evidence: tuple[OpponentDiscardEvidence, ...],
    tile_locations: tuple[TileLocationBelief, ...],
) -> tuple[OpponentWaitBelief, ...]:
    structures_by_player = {item.player_id: item for item in structures}
    evidence_by_player = {item.player_id: item for item in evidence}
    locations = {item.tile_index: item for item in tile_locations}
    unresolved_vec = tuple(max(0, int(locations[i].unresolved_count)) for i in range(27))
    swap_floors = compute_swap_floors_by_slot(public)
    result: list[OpponentWaitBelief] = []
    for player in public.players:
        if player.relative_position == 0 or bool(player.won.value):
            continue
        structure = structures_by_player[player.player_id]
        river_evidence = evidence_by_player[player.player_id]
        discard_count = river_evidence.discard_count
        meld_count = len(player.melds.value or ())
        slot = RELATIVE_TO_SLOT.get(player.relative_position)
        floor = swap_floors.get(slot) if slot is not None else None
        void_suit = player.void_suit.value
        holds_known_void = False
        if floor is not None and void_suit is not None:
            v_idx = SUITS.index(next(s for s in SUITS if s.value == void_suit))
            holds_known_void = any(floor[v_idx * 9 + r] > 0 for r in range(9))
        if holds_known_void:
            # Deterministic Sichuan Blood Battle rule (D32-A1): an opponent who still holds
            # an un-discarded void-suit tile swapped to them physically cannot be tenpai.
            result.append(
                OpponentWaitBelief(
                    player_id=player.player_id,
                    relative_position=player.relative_position,
                    tenpai_probability=0.0,
                    changed_wait_probability=0.0,
                    tile_probabilities=(0.0,) * 27,
                    patterns=(),
                    confidence=min(0.6, structure.confidence),
                )
            )
            continue
        tenpai = _estimate_tenpai_probability(
            river_evidence,
            void_suit,
            meld_count,
            public.wall_count.value,
        )
        tile_scores: list[float] = []
        discard_counts = river_evidence.tile_discard_counts
        passed_indices = {parse_tile(t).index for t in river_evidence.passed_since_tedashi}
        neighbor_factors = _discard_neighbor_factors(
            river_evidence.discard_contexts,
            void_suit,
            meld_count,
        )
        swap_factors = _swap_floor_factors(floor, unresolved_vec, discard_counts, meld_count)

        for index in range(27):
            tile = Tile.from_index(index)
            if void_suit == tile.suit.value:
                tile_scores.append(0.0)
                continue
            unres = unresolved_vec[index]
            if unres <= 0:
                tile_scores.append(0.0)
                continue
            # Sublinear availability: 1 unseen copy cannot form shanpon/pair wait easily,
            # while 2..4 unseen copies have diminishing marginal wait-likelihood gain.
            avail = 0.65 if unres == 1 else (1.0 + 0.15 * (unres - 2))
            shape_cap = _tile_shape_capacity(
                index, unresolved_vec, discard_counts, meld_count, passed_indices
            )
            suit_weight = structure.suit_distribution[SUITS.index(tile.suit)]
            # Genbutsu / own-discard evidence: a player who already discarded tile T
            # is far less likely to be waiting on T (soft decay, never hard zero because
            # Sichuan Mahjong allows wait-changes without permanent furiten).
            discarded = discard_counts[index] if index < len(discard_counts) else 0
            discard_factor = max(0.02, 0.12 ** discarded) if discarded > 0 else 1.0
            # Soft pass-hu / table-genbutsu evidence (P18-A): tiles discarded by other seats
            # since this opponent's last tedashi/meld without triggering a win are ~0.30x as
            # likely to be true waits (soft 0.20 preserves rare intentional pass-hu cases).
            passed_factor = 0.20 if index in passed_indices else 1.0
            nbr_factor = neighbor_factors[index] if discarded == 0 else 1.0
            swap_factor = swap_factors[index] if discarded == 0 else 1.0
            tile_scores.append(
                avail * shape_cap * (0.20 + suit_weight) * discard_factor * passed_factor * nbr_factor * swap_factor
            )
        total = sum(tile_scores)
        probabilities = tuple(score / total * tenpai for score in tile_scores) if total else (0.0,) * 27
        changed = min(
            0.9,
            max(
                river_evidence.wait_change_signal,
                river_evidence.repeated_tile_count * 0.12 + max(0, discard_count - 7) * 0.025,
            ),
        )
        ranked = sorted(range(27), key=lambda index: probabilities[index], reverse=True)
        patterns = tuple(
            WaitPattern(
                waits=tuple(tile_to_str(Tile.from_index(index)) for index in ranked[start : start + 2]),
                probability=min(1.0, sum(probabilities[index] for index in ranked[start : start + 2])),
                evidence=(
                    "tile availability and kabe shape capacity",
                    "opponent suit structure and suji evidence",
                    "discard mode and change-point evidence",
                ),
            )
            for start in range(0, min(4, len(ranked)), 2)
        )
        result.append(
            OpponentWaitBelief(
                player_id=player.player_id,
                relative_position=player.relative_position,
                tenpai_probability=tenpai,
                changed_wait_probability=changed,
                tile_probabilities=probabilities,
                patterns=patterns,
                confidence=min(0.6, structure.confidence),
            )
        )
    return tuple(result)
