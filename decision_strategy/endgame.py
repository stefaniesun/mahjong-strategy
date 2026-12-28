"""Bounded exact counts for review, using only the public decision snapshot.

A world is an ordered allocation to three seats. The unordered wall is its
remainder. Copies of one tile and alternate decompositions are indistinguishable.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from assistant.counting import compute_counts
from assistant.known_holdings import swap_floors
from assistant.state import AssistantState, PlayerView
from assistant.tiles import tidx, ttext
from assistant.winner_inference import STATUS_TOO_MANY, enumerate_hidden_hands
from decision_core.inference.behavioral_likelihood import hand_behavioral_log_likelihood
from decision_core.inference.opponent_evidence import (
    DiscardEventContext,
    analyze_opponent_discard_evidence,
)
from decision_core.types import PublicGameState
from decision_strategy.projection import assistant_view
from engine.config import RuleConfig, active_rule_config
from engine.fan_calc import _is_pongs_and_pair


@dataclass(frozen=True)
class EnumerationLimits:
    wall: int = 12
    single_live_wall: int = 24
    low_hidden_wall: int = 20
    low_hidden_threshold: int = 18
    worlds: int = 50_000
    hands_per_seat: int = 8_192
    pairs: int = 80_000
    use_behavioral_likelihood: bool = True


def effective_wall_limit(
    limits: EnumerationLimits,
    *,
    live_opponents: int,
    total_opponent_hidden: int,
) -> int:
    """Dynamic endgame trigger: widen wall threshold when opponents are mostly won or heavily melded."""
    if limits.wall <= 0:
        return 0
    cap = limits.wall
    if live_opponents == 1:
        cap = max(cap, limits.single_live_wall)
    if total_opponent_hidden <= limits.low_hidden_threshold:
        cap = max(cap, limits.low_hidden_wall)
    return cap


class _Limit(Exception):
    """An incomplete search must never report its prefix as a total."""


@dataclass
class _Domain:
    player: PlayerView
    hands: np.ndarray
    waits: list[int]


def _domain(state: AssistantState, player: PlayerView, caps: np.ndarray, floor: np.ndarray,
            limits: EnumerationLimits) -> _Domain:
    win = state.win_of(player.seat)
    # An observed winner has a fixed extra tile. For a live seat we ask which
    # hypothetical extra tile completes the hand, including dead waits.
    extras = [tidx(win.tile)] if win else [i for i in range(27) if ttext(i)[-1] != player.void_suit]
    unique: dict[bytes, int] = {}
    for extra in extras:
        available = caps.tolist()
        available[extra] = min(3, available[extra])
        status, hands = enumerate_hidden_hands(
            extra, len(player.melds), player.void_suit, tuple(available),
            limit=limits.hands_per_seat, floor=tuple(floor.tolist()),
        )
        if status == STATUS_TOO_MANY:
            raise _Limit("hands")
        for row in hands.astype(np.uint8, copy=False):
            key = row.tobytes()
            unique[key] = unique.get(key, 0) | (0 if win else 1 << extra)
        if len(unique) > limits.hands_per_seat:
            raise _Limit("hands")
    rows = np.frombuffer(b"".join(unique), dtype=np.uint8).reshape(-1, 27)
    return _Domain(player, rows, list(unique.values()))


def _indices(mask: int):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _capacity_masks(hands: np.ndarray) -> list[list[int]]:
    # For tile t and remaining supply n, bit i indicates hands[i,t] <= n.
    return [[int.from_bytes(np.packbits(col <= n, bitorder="little").tobytes(), "little")
             for n in range(5)] for col in hands.T]


def _join(domains: list[_Domain], supply: np.ndarray, limits: EnumerationLimits) -> np.ndarray:
    """Join the smallest domains first. Never construct the cartesian product."""
    order = sorted(range(3), key=lambda i: len(domains[i].hands))
    a, b, c = (domains[i].hands for i in order)
    mb, mc = _capacity_masks(b), _capacity_masks(c)
    used_b = [[(t, int(n)) for t, n in enumerate(h) if n] for h in b]
    pairs = 0
    results = []
    for i, hand in enumerate(a):
        left = (supply - hand).tolist()
        possible_b, possible_c = (1 << len(b)) - 1, (1 << len(c)) - 1
        for t in np.flatnonzero(hand):
            possible_b &= mb[t][left[t]]
            possible_c &= mc[t][left[t]]
        if not possible_c:
            continue
        pairs += possible_b.bit_count()
        if pairs > limits.pairs:
            raise _Limit("pairs")
        for j in _indices(possible_b):
            matches = possible_c
            for t, count in used_b[j]:
                matches &= mc[t][left[t] - count]
                if not matches:
                    break
            if len(results) + matches.bit_count() > limits.worlds:
                raise _Limit("worlds")
            results.extend((i, j, k) for k in _indices(matches))
    return np.asarray(results, dtype=np.int32).reshape(-1, 3)[:, np.argsort(order)]


def _codes(hand: np.ndarray) -> list[str]:
    return [ttext(t) for t, count in enumerate(hand) for _ in range(count)]


_LOG_FACT = np.array([0.0, 0.0, np.log(2.0), np.log(6.0), np.log(24.0)], dtype=np.float64)


def _world_probabilities(
    domains: list[_Domain],
    indices: np.ndarray,
    wall: np.ndarray,
    *,
    discard_contexts_by_seat: dict[int, tuple[DiscardEventContext, ...]] | None = None,
    use_behavioral_likelihood: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact hypergeometric prior combined with per-seat discard behavioral likelihood.

    Returns `(posterior_probs, hypergeometric_prior_probs)`.
    Behavioral likelihood applies to BOTH still-playing and already-won opponents, so
    a won seat's pre-win discards (e.g. discarding 6T into an exposed kong) directly
    break symmetry across constrained worlds!
    """
    log_prior = -_LOG_FACT[wall].sum(axis=1)
    for domain, ids in zip(domains, indices.T):
        log_prior -= _LOG_FACT[domain.hands[ids]].sum(axis=1)
    log_prior_norm = log_prior - log_prior.max()
    prior_w = np.exp(log_prior_norm)
    prior_probs = prior_w / float(prior_w.sum()) if float(prior_w.sum()) > 0.0 else np.full(len(indices), 1.0 / max(1, len(indices)))

    if not use_behavioral_likelihood or not discard_contexts_by_seat:
        return prior_probs, prior_probs

    log_post = log_prior.copy()
    for domain, ids in zip(domains, indices.T):
        ctxs = discard_contexts_by_seat.get(domain.player.seat)
        if not ctxs:
            continue
        seat_ll = hand_behavioral_log_likelihood(domain.hands, ctxs, void_suit=domain.player.void_suit)
        log_post += seat_ll[ids]
    log_post -= log_post.max()
    post_w = np.exp(np.maximum(log_post, -40.0))
    total = float(post_w.sum())
    post_probs = post_w / total if total > 0.0 else prior_probs
    return post_probs, prior_probs


def _exact_discard_ron_cost(
    hand_counts: np.ndarray,
    extra: int,
    *,
    meld_count: int,
    meld_suit_mask: int,
    meld_tile_counts: tuple[int, ...],
    context_fan: int,
    config: RuleConfig,
) -> float:
    """Exact Sichuan Mahjong discard-ron payout matching `engine.fan_calc.calculate_fan`."""
    counts = hand_counts.tolist()
    counts[extra] += 1

    # 1. Base hand pattern (mutually exclusive, same precedence as engine/fan_calc.py)
    if meld_count == 0 and all((c & 1) == 0 for c in counts):
        fan = 2  # seven_pairs
    elif meld_count == 4:
        fan = 2  # jin_gou_diao
    elif _is_pongs_and_pair(tuple(counts)):
        fan = 1  # all_pongs
    else:
        fan = 0  # ping_hu

    # 2. Pure suit (all concealed + extra + meld tiles in one suit)
    suit_mask = meld_suit_mask
    if any(counts[0:9]):
        suit_mask |= 1
    if any(counts[9:18]):
        suit_mask |= 2
    if any(counts[18:27]):
        suit_mask |= 4
    if suit_mask in (1, 2, 4):
        fan += 2

    # 3. Roots (tile indices with >=4 copies across hand + extra + melds)
    for idx in range(27):
        if counts[idx] + meld_tile_counts[idx] >= 4:
            fan += 1

    # 4. Context fan (after_kong / haidi) + cap
    fan = min(fan + context_fan, config.max_fan)
    return float(config.base_score * (1 << fan))


def _summary(
    domains: list[_Domain],
    supply: np.ndarray,
    indices: np.ndarray,
    *,
    discard_contexts_by_seat: dict[int, tuple[DiscardEventContext, ...]] | None = None,
    use_behavioral_likelihood: bool = True,
    rule_config: RuleConfig | None = None,
    context_fan: int = 0,
) -> dict:
    config = rule_config or active_rule_config()
    wall = np.broadcast_to(supply, (len(indices), 27)).copy()
    for domain, ids in zip(domains, indices.T):
        wall -= domain.hands[ids]
    probs, prior_probs = _world_probabilities(
        domains,
        indices,
        wall,
        discard_contexts_by_seat=discard_contexts_by_seat,
        use_behavioral_likelihood=use_behavioral_likelihood,
    )
    suits = wall.reshape(-1, 3, 9).sum(axis=2)
    in_wall = (wall > 0) @ (1 << np.arange(27, dtype=np.int64))
    bit_positions = np.arange(27, dtype=np.int64)[None, :]
    ron_counts = np.zeros((len(indices), 27), dtype=np.int8)
    dealin_by_seat: dict[str, list[float]] = {}
    expected_cost_total = np.zeros(27, dtype=np.float64)
    expected_cost_by_seat: dict[str, list[float]] = {}
    seats = []
    for domain, ids in zip(domains, indices.T):
        distinct = np.unique(ids)
        seat = {"seat": domain.player.seat, "won": domain.player.won,
                "independent": len(domain.hands), "compatible": len(distinct)}
        if not domain.player.won:
            masks = np.asarray(domain.waits, dtype=np.int64)
            world_masks = masks[ids]
            hits = ((world_masks[:, None] >> bit_positions) & 1).astype(np.int8)
            ron_counts += hits
            dealin_by_seat[str(domain.player.seat)] = [round(float(v), 6) for v in (probs @ hits)]

            # Exact expected deal-in cost via linearity of expectation over distinct hands:
            # E[cost_s(t)] = sum_{h in distinct} P(H_s = h) * payout(h, melds_s, t).
            hand_probs = np.bincount(ids, weights=probs, minlength=len(domain.hands))
            meld_count = len(domain.player.melds)
            meld_suit_mask = 0
            meld_tile_counts_list = [0] * 27
            for meld in domain.player.melds:
                m_idx = tidx(meld.tile)
                meld_suit_mask |= 1 << (m_idx // 9)
                meld_tile_counts_list[m_idx] += meld.size
            meld_tile_counts = tuple(meld_tile_counts_list)
            seat_cost = np.zeros(27, dtype=np.float64)
            for hid in distinct:
                p_h = float(hand_probs[hid])
                if p_h <= 0.0:
                    continue
                h_counts = domain.hands[hid]
                for extra in _indices(int(masks[hid])):
                    seat_cost[extra] += p_h * _exact_discard_ron_cost(
                        h_counts,
                        extra,
                        meld_count=meld_count,
                        meld_suit_mask=meld_suit_mask,
                        meld_tile_counts=meld_tile_counts,
                        context_fan=context_fan,
                        config=config,
                    )
            expected_cost_total += seat_cost
            expected_cost_by_seat[str(domain.player.seat)] = [round(float(v), 6) for v in seat_cost]

            groups = Counter(int(m) for m in masks[distinct])
            seat["wait_groups"] = len(groups)
            seat["no_wall_outs"] = int(np.count_nonzero((world_masks & in_wall) == 0))
            seat["waits"] = [
                {"tiles": [ttext(t) for t in _indices(m)], "hands": count}
                for m, count in sorted(groups.items(), key=lambda item: (-item[1], item[0]))
            ]
        seats.append(seat)

    weighted_wall_prob = [round(float(v), 6) for v in (probs @ (wall > 0).astype(np.float64))]
    expected_wall_copies = [round(float(v), 6) for v in (probs @ wall.astype(np.float64))]
    weighted_dealin_prob = [round(float(v), 6) for v in (probs @ (ron_counts >= 1).astype(np.float64))]
    weighted_multi_ron_prob = [round(float(v), 6) for v in (probs @ (ron_counts >= 2).astype(np.float64))]
    expected_dealin_cost = [round(float(v), 6) for v in expected_cost_total]

    result = {
        "status": "complete", "worlds": len(indices), "seats": seats,
        "walls": len(set(map(bytes, wall))),
        "suit_ranges": [[int(col.min()), int(col.max())] for col in suits.T],
        "certain_wall": _codes(wall.min(axis=0)),
        "weighted_wall_prob": weighted_wall_prob,
        "expected_wall_copies": expected_wall_copies,
        "weighted_dealin_prob": weighted_dealin_prob,
        "weighted_multi_ron_prob": weighted_multi_ron_prob,
        "dealin_by_seat": dealin_by_seat,
        "expected_dealin_cost": expected_dealin_cost,
        "expected_dealin_cost_by_seat": expected_cost_by_seat,
    }
    if len(indices) <= 12:
        result["allocations"] = [
            {"hands": [_codes(d.hands[i]) for d, i in zip(domains, row)], "wall": _codes(rest),
             "weight": round(float(prob), 6), "prior_weight": round(float(pprob), 6)}
            for row, rest, prob, pprob in zip(indices, wall, probs, prior_probs)
        ]
    return result


def enumerate_endgame(public: PublicGameState, limits: EnumerationLimits = EnumerationLimits()) -> dict | None:
    """Condition on each still-playing opponent being ready, never on hidden truth."""
    if (public.phase.value != "play" or public.wall_count.value is None
            or not public.legal_actions.value
            or public.players[public.perspective_player].won.value or public.pending_rob_kong.value):
        return None
    state = assistant_view(public)
    players = state.opponents()
    live_opponents = sum(not p.won for p in players)
    total_opp_hidden = sum(p.hidden_count for p in players)
    wall_cap = effective_wall_limit(
        limits,
        live_opponents=live_opponents,
        total_opponent_hidden=total_opp_hidden,
    )
    if public.wall_count.value > wall_cap:
        return None
    for p in players:
        win = state.win_of(p.seat)
        if (not p.void_suit or p.won != bool(win) or (win and not win.tile)
                or p.hidden_count != 13 - 3 * len(p.melds)):
            return {"status": "incomplete"}
    counts = compute_counts(state)
    supply = np.array(counts.unseen, dtype=np.int16)
    floors = swap_floors(state)
    mandatory = np.array([floors.get(p.seat, (0,) * 27) for p in players], dtype=np.int16)
    free = supply - mandatory.sum(axis=0)
    if (max(counts.seen) > 4 or free.min() < 0
            or supply.sum() != state.wall_count + sum(p.hidden_count for p in players)):
        return {"status": "incomplete"}
    try:
        domains = []
        for player, floor in zip(players, mandatory):
            domain = _domain(state, player, free + floor, floor, limits)
            if not len(domain.hands):
                return {"status": "no_match"}
            domains.append(domain)
        indices = _join(domains, supply, limits)
    except _Limit as exc:
        return {"status": "limit", "reason": str(exc), "limit": limits.worlds}
    if not len(indices):
        return {"status": "no_match"}
    ev_rows = analyze_opponent_discard_evidence(public) if limits.use_behavioral_likelihood else ()
    contexts_by_seat = {row.player_id: row.discard_contexts for row in ev_rows if row.discard_contexts}
    context_fan = int(state.draw_after_kong) + int(state.draw_was_last)
    return _summary(
        domains,
        supply,
        indices,
        discard_contexts_by_seat=contexts_by_seat,
        use_behavioral_likelihood=limits.use_behavioral_likelihood,
        rule_config=state.rule_config,
        context_fan=context_fan,
    )
