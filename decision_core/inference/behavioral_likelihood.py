"""General Bayesian behavioral likelihood P(discard history | concealed hand).

Shared across both still-playing AND already-won opponents (in Sichuan "Blood Battle"
Mahjong, won seats lock 3..13 concealed tiles whose identity tightly constrains the
remaining live opponents' waits!).

Principled soft penalties (never hard-zeroing valid hands so wait-changes remain possible):
1. Own-copy contradiction: discarding tile d lowers the likelihood of still holding d.
2. Adjacent 4-tile run contradiction: discarding d when candidate hand holds a complete
   3-tile run immediately adjacent to d (e.g., discarding 6T while holding 345T -> 3456T
   nobetan/suji-swap block). Penalized more strongly when d was live/tedashi or when its
   suji partner (3T) was already visible on the table.
3. Direct neighbor proximity: holding immediate rank neighbors (d-1 or d+1) is mildly less
   consistent with cutting d than holding disconnected tiles further away (e.g., 234T
   with no 5T/6T/7T when cutting 6T).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from decision_core.inference.opponent_evidence import DiscardEventContext

_SUIT_ORDER = ("W", "T", "B")


def _tile_idx(tile_text: str) -> int:
    suit_i = _SUIT_ORDER.index(tile_text[-1])
    return suit_i * 9 + int(tile_text[:-1]) - 1


def contexts_from_plain_discards(
    discards: Sequence[str],
    tsumogiri: Sequence[bool] = (),
) -> tuple[DiscardEventContext, ...]:
    """Build basic DiscardEventContext sequence from a plain river/discards tuple."""
    n = len(discards)
    if n == 0:
        return ()
    has_modes = len(tsumogiri) == n
    return tuple(
        DiscardEventContext(
            tile_index=_tile_idx(tile_text),
            tile=tile_text,
            turn_rank=i,
            recency=round((i + 1) / n, 4),
            mode=("tsumogiri" if tsumogiri[i] else "tedashi") if has_modes else None,
        )
        for i, tile_text in enumerate(discards)
    )


def _event_strength(ctx: DiscardEventContext) -> float:
    """Compute salience weight alpha(e) in [0.35, 1.80] for a single discard event."""
    recency_w = 0.55 + 0.45 * max(0.0, min(1.0, float(ctx.recency)))
    mode_w = 1.25 if ctx.mode == "tedashi" else 0.65 if ctx.mode == "tsumogiri" else 1.0
    live_w = 1.20 if ctx.prior_visible_count == 0 else 0.90 if ctx.prior_visible_count >= 2 else 1.0
    suji_w = 1.15 if (ctx.prior_visible_count == 0 and ctx.suji_partner_visible) else 1.0
    claim_w = 1.15 if ctx.claimed_by_meld else 1.0
    return max(0.35, min(1.80, recency_w * mode_w * live_w * suji_w * claim_w))


def hand_behavioral_log_likelihood(
    hands: np.ndarray,
    contexts: Sequence[DiscardEventContext],
    *,
    void_suit: str | None = None,
) -> np.ndarray:
    """Vectorized relative log-likelihood for an (N, 27) matrix of candidate concealed hands."""
    n_hands = len(hands)
    if n_hands == 0 or not contexts:
        return np.zeros(n_hands, dtype=np.float64)

    log_l = np.zeros(n_hands, dtype=np.float64)
    void_idx = _SUIT_ORDER.index(void_suit) if void_suit in _SUIT_ORDER else -1

    for ctx in contexts:
        d = ctx.tile_index
        suit_i = d // 9
        if suit_i == void_idx:
            # Void-suit discards are mandatory clearing actions and carry no shape penalty.
            continue
        rank = d % 9
        base = suit_i * 9
        alpha = _event_strength(ctx)

        # 1. Own-copy contradiction: player discarded d yet candidate still holds copies of d
        own_copies = hands[:, d]
        if own_copies.any():
            log_l -= 0.70 * alpha * own_copies

        # 2. Adjacent 4-tile run contradiction: e.g. discarded 6T while holding complete 345T or 789T
        adj_run_pen = 0.85 if (ctx.prior_visible_count == 0 and ctx.suji_partner_visible) else 0.50
        if rank >= 3:
            has_low_run = (hands[:, base + rank - 3] > 0) & (hands[:, base + rank - 2] > 0) & (hands[:, base + rank - 1] > 0)
            if has_low_run.any():
                log_l -= adj_run_pen * alpha * has_low_run
        if rank <= 5:
            has_high_run = (hands[:, base + rank + 1] > 0) & (hands[:, base + rank + 2] > 0) & (hands[:, base + rank + 3] > 0)
            if has_high_run.any():
                log_l -= adj_run_pen * alpha * has_high_run

        # 3. Direct neighbor proximity (holding d-1 or d+1 when discarding d)
        neighbors = np.zeros(n_hands, dtype=np.float64)
        if rank > 0:
            neighbors += hands[:, base + rank - 1]
        if rank < 8:
            neighbors += hands[:, base + rank + 1]
        if neighbors.any():
            log_l -= 0.22 * alpha * np.minimum(2.0, neighbors)

    return log_l


def hand_behavioral_weights(
    hands: np.ndarray,
    contexts: Sequence[DiscardEventContext],
    *,
    void_suit: str | None = None,
) -> np.ndarray:
    """Positive relative behavioral likelihood multipliers in (0, 1] (max = 1.0)."""
    if len(hands) == 0:
        return np.zeros(0, dtype=np.float64)
    if not contexts:
        return np.ones(len(hands), dtype=np.float64)
    log_l = hand_behavioral_log_likelihood(hands, contexts, void_suit=void_suit)
    log_l = log_l - float(log_l.max())
    return np.exp(np.maximum(log_l, -30.0))
