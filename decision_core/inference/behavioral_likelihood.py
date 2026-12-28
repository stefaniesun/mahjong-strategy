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
    """Vectorized relative log-likelihood for an (N, 27) matrix of candidate concealed hands.

    Stage-aware behavioral evidence grounded in 400-game strong-table Oracle truth:
    - Early non-void tedashi (1st–2nd non-void discard, "早打孤张"): strongly implies
      no own copies (0.29x), no immediate neighbors d±1 (0.60x) or d±2 (0.77x), and
      no adjacent 3-tile run (0.76x).
    - Tsumogiri: mild own-copy (0.67x) and immediate neighbor (0.82x) depletion.
    - Mid tedashi (3rd–4th non-void): own-copy negative (0.59x), neighbors neutral.
    - Late tedashi (5th+ non-void, "晚打靠张"): own-copy negative (0.64x), while
      adjacent 3-tile runs (1.19x) and connected neighbors d±1/d±2 (1.07–1.12x) are
      mildly enriched rather than penalized.
    - 4-meld tanki (1 concealed tile, 金钩钓): latest non-void tedashi breaks the
      final 2-tile shape, strongly enriching d±1/d±2 (~3x).
    """
    n_hands = len(hands)
    if n_hands == 0 or not contexts:
        return np.zeros(n_hands, dtype=np.float64)

    log_l = np.zeros(n_hands, dtype=np.float64)
    void_idx = _SUIT_ORDER.index(void_suit) if void_suit in _SUIT_ORDER else -1

    is_single_tile_tanki = bool(n_hands > 0 and int(hands[0].sum()) == 1 and np.all(hands.sum(axis=1) == 1))
    nv_contexts = [c for c in contexts if (c.tile_index // 9) != void_idx]
    if not nv_contexts:
        return log_l

    tedashi_nv = [c for c in nv_contexts if c.mode != "tsumogiri"]
    tanki_pivot: DiscardEventContext | None = None
    if is_single_tile_tanki:
        tanki_pivot = tedashi_nv[-1] if tedashi_nv else nv_contexts[-1]

    for nv_i, ctx in enumerate(nv_contexts):
        d = ctx.tile_index
        suit_i = d // 9
        rank = d % 9
        base = suit_i * 9
        is_tsu = ctx.mode == "tsumogiri"
        is_early = (not is_tsu) and (nv_i <= 1)
        is_late = (not is_tsu) and (nv_i >= 4)

        live_w = 1.15 if ctx.prior_visible_count == 0 else 0.90 if ctx.prior_visible_count >= 2 else 1.0
        suji_w = 1.10 if (ctx.prior_visible_count == 0 and ctx.suji_partner_visible) else 1.0
        claim_w = 1.10 if ctx.claimed_by_meld else 1.0
        sal = live_w * suji_w * claim_w

        # 1. Own-copy contradiction across all stages (strongest on early isolated discards).
        own_copies = hands[:, d]
        if own_copies.any():
            own_pen = 1.05 if is_early else (0.45 if is_tsu else 0.55)
            log_l -= own_pen * sal * own_copies

        if is_single_tile_tanki:
            # For 4-meld 金钩钓, the latest non-void tedashi discard breaks the final 2-tile block,
            # making d±1 and d±2 neighbors substantially MORE likely to be the 1 remaining tile.
            if ctx is tanki_pivot:
                alpha = _event_strength(ctx)
                near = np.zeros(n_hands, dtype=np.float64)
                for delta in (-2, -1, 1, 2):
                    nr = rank + delta
                    if 0 <= nr <= 8:
                        near += hands[:, base + nr]
                if near.any():
                    log_l += 0.65 * alpha * np.minimum(1.0, near)
            continue

        # 2 & 3. Stage-dependent adjacent 3-tile run & neighbor likelihood.
        if is_early:
            adj_run_pen = 0.55 if (ctx.prior_visible_count == 0 and ctx.suji_partner_visible) else 0.30
            if rank >= 3:
                has_low_run = (hands[:, base + rank - 3] > 0) & (hands[:, base + rank - 2] > 0) & (hands[:, base + rank - 1] > 0)
                if has_low_run.any():
                    log_l -= adj_run_pen * sal * has_low_run
            if rank <= 5:
                has_high_run = (hands[:, base + rank + 1] > 0) & (hands[:, base + rank + 2] > 0) & (hands[:, base + rank + 3] > 0)
                if has_high_run.any():
                    log_l -= adj_run_pen * sal * has_high_run

            nbr1 = np.zeros(n_hands, dtype=np.float64)
            if rank > 0:
                nbr1 += hands[:, base + rank - 1]
            if rank < 8:
                nbr1 += hands[:, base + rank + 1]
            if nbr1.any():
                log_l -= 0.38 * sal * np.minimum(2.0, nbr1)

            nbr2 = np.zeros(n_hands, dtype=np.float64)
            if rank >= 2:
                nbr2 += hands[:, base + rank - 2]
            if rank <= 6:
                nbr2 += hands[:, base + rank + 2]
            if nbr2.any():
                log_l -= 0.16 * sal * np.minimum(2.0, nbr2)
        elif is_tsu:
            nbr1 = np.zeros(n_hands, dtype=np.float64)
            if rank > 0:
                nbr1 += hands[:, base + rank - 1]
            if rank < 8:
                nbr1 += hands[:, base + rank + 1]
            if nbr1.any():
                log_l -= 0.14 * sal * np.minimum(2.0, nbr1)
        elif is_late:
            if rank >= 3:
                has_low_run = (hands[:, base + rank - 3] > 0) & (hands[:, base + rank - 2] > 0) & (hands[:, base + rank - 1] > 0)
                if has_low_run.any():
                    log_l += 0.15 * sal * has_low_run
            if rank <= 5:
                has_high_run = (hands[:, base + rank + 1] > 0) & (hands[:, base + rank + 2] > 0) & (hands[:, base + rank + 3] > 0)
                if has_high_run.any():
                    log_l += 0.15 * sal * has_high_run

            near = np.zeros(n_hands, dtype=np.float64)
            for delta in (-2, -1, 1, 2):
                nr = rank + delta
                if 0 <= nr <= 8:
                    near += hands[:, base + nr]
            if near.any():
                log_l += 0.07 * sal * np.minimum(2.0, near)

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
