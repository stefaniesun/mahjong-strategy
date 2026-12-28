"""Bounded exact counts for review, using only the public decision snapshot.

A world is an ordered allocation to three seats. The unordered wall is its
remainder. Copies of one tile and alternate decompositions are indistinguishable.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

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
from engine.fan_calc import WinContext, _is_pongs_and_pair, calculate_fan
from engine.hand import Hand
from engine.meld import Meld, MeldKind
from engine.tiles import Tile
from engine.ting_check import ting_tiles

_SUIT_TO_IDX = {"W": 0, "T": 1, "B": 2}
_TWO_SUIT_SUBSETS = ((0, 1), (0, 2), (1, 2))


@lru_cache(maxsize=65536)
def _suit_all_melds(counts9: tuple[int, ...]) -> bool:
    for i, c in enumerate(counts9):
        if c:
            break
    else:
        return True
    work = list(counts9)
    if work[i] >= 3:
        work[i] -= 3
        if _suit_all_melds(tuple(work)):
            return True
        work[i] += 3
    if i <= 6 and work[i + 1] > 0 and work[i + 2] > 0:
        work[i] -= 1
        work[i + 1] -= 1
        work[i + 2] -= 1
        if _suit_all_melds(tuple(work)):
            return True
    return False


@lru_cache(maxsize=65536)
def _suit_pair_and_melds(counts9: tuple[int, ...]) -> bool:
    for i, c in enumerate(counts9):
        if c >= 2:
            work = list(counts9)
            work[i] -= 2
            if _suit_all_melds(tuple(work)):
                return True
    return False


def _waits_for_melded_hand(counts27: list[int], void_idx: int | None, meld_copies: tuple[int, ...]) -> int:
    """Bitmask of winning tiles for a concealed hand with >=1 meld (no seven pairs)."""
    s_sums = (sum(counts27[0:9]), sum(counts27[9:18]), sum(counts27[18:27]))
    # Check each suit that could legally accept the winning tile so residues become one 2 and two 0s.
    mask = 0
    for s in range(3):
        if s == void_idx:
            continue
        rem = [s_sums[0] % 3, s_sums[1] % 3, s_sums[2] % 3]
        rem[s] = (rem[s] + 1) % 3
        if sorted(rem) != [0, 0, 2]:
            continue
        # Other two suits must already decompose into melds (or pair+melds if one of them has rem==2).
        other_ok = True
        for os_idx in range(3):
            if os_idx == s:
                continue
            seg = tuple(counts27[os_idx * 9:(os_idx + 1) * 9])
            ok = _suit_pair_and_melds(seg) if rem[os_idx] == 2 else _suit_all_melds(seg)
            if not ok:
                other_ok = False
                break
        if not other_ok:
            continue
        need_pair = rem[s] == 2
        base = s * 9
        seg_list = counts27[base:base + 9]
        for r in range(9):
            idx = base + r
            if counts27[idx] + meld_copies[idx] >= 4:
                continue
            # Winning tile must touch an existing tile in this suit (or form pair/meld).
            if seg_list[r] == 0 and (r == 0 or seg_list[r - 1] == 0) and (r == 8 or seg_list[r + 1] == 0):
                continue
            seg_list[r] += 1
            seg_t = tuple(seg_list)
            if _suit_pair_and_melds(seg_t) if need_pair else _suit_all_melds(seg_t):
                mask |= 1 << idx
            seg_list[r] -= 1
    return mask


def _is_melded_win(counts27: list[int], void_idx: int | None) -> bool:
    """True iff `counts27` (with >=1 fixed meld) has 0 void tiles and forms 1 pair + melds."""
    if void_idx is not None and sum(counts27[void_idx * 9:(void_idx + 1) * 9]) > 0:
        return False
    rem = [sum(counts27[0:9]) % 3, sum(counts27[9:18]) % 3, sum(counts27[18:27]) % 3]
    if sorted(rem) != [0, 0, 2]:
        return False
    for s in range(3):
        seg = tuple(counts27[s * 9:(s + 1) * 9])
        ok = _suit_pair_and_melds(seg) if rem[s] == 2 else _suit_all_melds(seg)
        if not ok:
            return False
    return True


def _player_meld_copies(player: PlayerView) -> tuple[int, ...]:
    copies = [0] * 27
    for meld in player.melds:
        copies[tidx(meld.tile)] += meld.size
    return tuple(copies)


def _pong_into_tenpai_info(
    hand: np.ndarray,
    void_suit: str | None,
    meld_copies: tuple[int, ...],
) -> tuple[int, dict[int, int]]:
    """Return `(pong_mask, {pong_tile_idx: union_post_waits_mask})` for an unready hand."""
    void_idx = _SUIT_TO_IDX.get(void_suit) if void_suit else None
    pong_mask = 0
    post_waits: dict[int, int] = {}
    counts = hand.tolist()
    for t in range(27):
        if counts[t] < 2:
            continue
        if void_idx is not None and (t // 9) == void_idx:
            continue
        # Simulate ponging t: remove 2 copies from concealed hand, add 3 to meld_copies.
        counts[t] -= 2
        m_after = list(meld_copies)
        m_after[t] += 3
        m_after_t = tuple(m_after)
        union_waits = 0
        for u in range(27):
            if counts[u] == 0:
                continue
            counts[u] -= 1
            # Only tenpai if void suit is completely cleared after discard u.
            if void_idx is None or sum(counts[void_idx * 9:(void_idx + 1) * 9]) == 0:
                wmask = _waits_for_melded_hand(counts, void_idx, m_after_t)
                if wmask:
                    union_waits |= wmask
            counts[u] += 1
        counts[t] += 2
        if union_waits:
            pong_mask |= 1 << t
            post_waits[t] = union_waits
    return pong_mask, post_waits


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
    proven_unready: bool = False


def _tighten_unconditional_caps(
    players: list[PlayerView],
    supply: np.ndarray,
    mandatory: np.ndarray,
    free: np.ndarray,
    seat_idx: int,
) -> np.ndarray:
    """Tightest unconditional tile upper bounds for seat_idx without assuming live opponents are tenpai.

    Only already-won opponents are unconditionally known to hold 0 tiles of their void suit.
    """
    avail = (free + mandatory[seat_idx]).astype(np.int16, copy=True)
    others = [j for j in range(len(players)) if j != seat_idx]
    for subset in _TWO_SUIT_SUBSETS:
        tile_indices = [s * 9 + r for s in subset for r in range(9)]
        forced_in_subset = 0
        for j in others:
            other = players[j]
            v_idx = _SUIT_TO_IDX.get(other.void_suit)
            if other.won and v_idx is not None and v_idx not in subset:
                forced_in_subset += other.hidden_count
            else:
                forced_in_subset += int(mandatory[j, tile_indices].sum())
        supply_in_subset = int(supply[tile_indices].sum())
        max_remaining = max(0, supply_in_subset - forced_in_subset)
        if max_remaining == 0:
            for ti in tile_indices:
                avail[ti] = int(mandatory[seat_idx, ti])
    return avail


def _enumerate_unready_domain(
    player: PlayerView,
    caps: np.ndarray,
    floor: np.ndarray,
    limits: EnumerationLimits,
) -> _Domain:
    """Enumerate all valid non-void concealed hands of size `player.hidden_count` for a proven-unready seat."""
    void_idx = _SUIT_TO_IDX.get(player.void_suit)
    base = floor.astype(np.int16, copy=True)
    extra_caps = np.maximum(0, caps - base)
    if void_idx is not None:
        extra_caps[void_idx * 9:(void_idx + 1) * 9] = 0
    need = player.hidden_count - int(base.sum())
    if need < 0 or int(extra_caps.sum()) < need:
        return _Domain(player, np.zeros((0, 27), dtype=np.uint8), [], proven_unready=True)
    active = [int(i) for i in np.flatnonzero(extra_caps)]
    suffix = [0] * (len(active) + 1)
    for k in range(len(active) - 1, -1, -1):
        suffix[k] = suffix[k + 1] + int(extra_caps[active[k]])
    rows: list[list[int]] = []
    cur = base.tolist()

    def dfs(pos: int, rem: int) -> None:
        if rem == 0:
            rows.append(cur.copy())
            if len(rows) > limits.hands_per_seat:
                raise _Limit("unready_hands")
            return
        if pos == len(active) or rem > suffix[pos]:
            return
        t = active[pos]
        cap_t = int(extra_caps[t])
        max_take = min(cap_t, rem)
        min_take = max(0, rem - suffix[pos + 1])
        for take in range(max_take, min_take - 1, -1):
            cur[t] += take
            dfs(pos + 1, rem - take)
            cur[t] -= take

    dfs(0, need)
    arr = np.asarray(rows, dtype=np.uint8).reshape(-1, 27) if rows else np.zeros((0, 27), dtype=np.uint8)
    return _Domain(player, arr, [0] * len(arr), proven_unready=True)


def _compatible_with_won_seats(
    live_domain: _Domain,
    won_domains: list[_Domain],
    supply: np.ndarray,
) -> bool:
    """Return whether at least one hand in live_domain fits alongside all already-won seats."""
    if not won_domains:
        return len(live_domain.hands) > 0
    if len(won_domains) == 1:
        w0 = won_domains[0].hands
        m0 = _capacity_masks(w0)
        full0 = (1 << len(w0)) - 1
        for h in live_domain.hands:
            left = (supply - h).tolist()
            ok = full0
            for t in np.flatnonzero(h):
                ok &= m0[t][left[t]]
                if not ok:
                    break
            if ok:
                return True
        return False
    # 2 won seats: exact join check
    w0, w1 = won_domains[0].hands, won_domains[1].hands
    m0, m1 = _capacity_masks(w0), _capacity_masks(w1)
    used0 = [[(t, int(n)) for t, n in enumerate(h) if n] for h in w0]
    full0, full1 = (1 << len(w0)) - 1, (1 << len(w1)) - 1
    for h in live_domain.hands:
        left = (supply - h).tolist()
        p0, p1 = full0, full1
        for t in np.flatnonzero(h):
            p0 &= m0[t][left[t]]
            p1 &= m1[t][left[t]]
            if not p0 or not p1:
                break
        if not p0 or not p1:
            continue
        for j in _indices(p0):
            m = p1
            for t, cnt in used0[j]:
                m &= m1[t][left[t] - cnt]
                if not m:
                    break
            if m:
                return True
    return False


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


def _self_genbutsu_and_passed_masks(
    public: PublicGameState,
    state: AssistantState,
) -> tuple[dict[int, int], dict[int, int]]:
    """Compute per-seat bitmasks of:
    1) `self_genbutsu`: tiles discarded by the seat itself since its last hand-shape change
       (last tedashi tile + all subsequent tsumogiri tiles + current pending_discard by this seat).
       A player holding a hand that wins on tile T would have self-drawn/won instead of discarding T.
    2) `passed_other`: tiles discarded by other seats since this seat's last tedashi/meld.
    """
    self_sets: dict[int, set[int]] = {s: set() for s in range(4)}
    for ev in public.events:
        seat = ev.player_id
        if ev.kind in {"pong", "kong"}:
            self_sets[seat].clear()
        elif ev.kind == "discard" and ev.tile:
            ti = tidx(ev.tile)
            if ev.mode == "tsumogiri":
                self_sets[seat].add(ti)
            else:
                self_sets[seat] = {ti}
    if state.pending_discard is not None:
        d_seat, d_tile = state.pending_discard
        self_sets[d_seat].add(tidx(d_tile))

    self_masks = {s: sum(1 << ti for ti in tiles) for s, tiles in self_sets.items()}
    passed_masks: dict[int, int] = {}
    for p in state.players:
        pm = 0
        for code in p.passed_since_tedashi:
            pm |= 1 << tidx(code)
        passed_masks[p.seat] = pm
    return self_masks, passed_masks


def _world_probabilities(
    domains: list[_Domain],
    indices: np.ndarray,
    wall: np.ndarray,
    *,
    discard_contexts_by_seat: dict[int, tuple[DiscardEventContext, ...]] | None = None,
    self_genbutsu_masks: dict[int, int] | None = None,
    passed_wait_masks: dict[int, int] | None = None,
    use_behavioral_likelihood: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact hypergeometric prior combined with per-seat discard behavioral likelihood
    and self-discard genbutsu wait exclusion.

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

    log_post = log_prior.copy()
    valid_genbutsu = np.ones(len(indices), dtype=bool)
    if self_genbutsu_masks:
        for domain, ids in zip(domains, indices.T):
            if domain.player.won or domain.proven_unready:
                continue
            gmask = self_genbutsu_masks.get(domain.player.seat, 0)
            if gmask:
                wmasks = np.asarray(domain.waits, dtype=np.int64)[ids]
                valid_genbutsu &= (wmasks & gmask) == 0

    if use_behavioral_likelihood:
        if discard_contexts_by_seat:
            for domain, ids in zip(domains, indices.T):
                ctxs = discard_contexts_by_seat.get(domain.player.seat)
                if not ctxs:
                    continue
                seat_ll = hand_behavioral_log_likelihood(domain.hands, ctxs, void_suit=domain.player.void_suit)
                log_post += seat_ll[ids]
        if passed_wait_masks:
            for domain, ids in zip(domains, indices.T):
                if domain.player.won or domain.proven_unready:
                    continue
                pmask = passed_wait_masks.get(domain.player.seat, 0)
                if pmask:
                    wmasks = np.asarray(domain.waits, dtype=np.int64)[ids]
                    log_post -= 3.0 * ((wmasks & pmask) != 0).astype(np.float64)

    if valid_genbutsu.any() and not valid_genbutsu.all():
        max_valid = float(log_post[valid_genbutsu].max())
        post_w = np.zeros(len(indices), dtype=np.float64)
        post_w[valid_genbutsu] = np.exp(np.maximum(log_post[valid_genbutsu] - max_valid, -40.0))
    else:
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


def _evaluate_legal_kongs(
    public: PublicGameState,
    state: AssistantState,
    wall: np.ndarray,
    probs: np.ndarray,
    ron_counts: np.ndarray,
    weighted_dealin_prob: list[float],
    next_draw_zimo_prob: float,
) -> dict[str, dict]:
    """Exact replacement-draw lookahead for every legal kong action at this endgame node."""
    legal_kongs = [
        a for a in (public.legal_actions.value or ())
        if a.get("kind") == "kong" and a.get("tile") and a.get("kong_kind")
    ]
    if not legal_kongs or not len(wall):
        return {}
    wall_total = int(wall[0].sum())
    if wall_total <= 0:
        return {}
    hero = state.players[state.perspective]
    hero_void_idx = _SUIT_TO_IDX.get(hero.void_suit) if hero.void_suit else None
    base_counts = [0] * 27
    for tile in state.own_hand:
        base_counts[tidx(tile)] += 1
    base_meld_copies = list(_player_meld_copies(hero))
    # Which tiles appear in the wall in at least one enumerated world
    active_wall_tiles = [int(t) for t in np.flatnonzero(wall.any(axis=0))]
    ron_any = ron_counts >= 1  # (W, 27) bool

    results: dict[str, dict] = {}
    for action in legal_kongs:
        tile_code = str(action["tile"])
        kong_kind = str(action["kong_kind"])
        k_idx = tidx(tile_code)
        counts_after = list(base_counts)
        meld_after = list(base_meld_copies)
        if kong_kind == "concealed":
            if counts_after[k_idx] < 4:
                continue
            counts_after[k_idx] -= 4
            meld_after[k_idx] += 4
            rob_kong_prob = 0.0
        elif kong_kind == "added":
            if counts_after[k_idx] < 1:
                continue
            counts_after[k_idx] -= 1
            meld_after[k_idx] += 1
            rob_kong_prob = float(weighted_dealin_prob[k_idx])
        elif kong_kind == "exposed":
            if counts_after[k_idx] < 3:
                continue
            counts_after[k_idx] -= 3
            meld_after[k_idx] += 4
            rob_kong_prob = 0.0
        else:
            continue
        meld_after_t = tuple(meld_after)

        kong_win_prob = 0.0
        tenpai_prob = 0.0
        safe_tenpai_prob = 0.0
        draw_plan: list[dict] = []

        for w in active_wall_tiles:
            w_weights = probs * (wall[:, w].astype(np.float64) / float(wall_total))
            p_draw = float(w_weights.sum())
            if p_draw <= 1e-12:
                continue
            hand_w = list(counts_after)
            hand_w[w] += 1
            if _is_melded_win(hand_w, hero_void_idx):
                kong_win_prob += p_draw
                tenpai_prob += p_draw
                safe_tenpai_prob += p_draw
                draw_plan.append({
                    "draw": ttext(w),
                    "prob": round(p_draw, 4),
                    "outcome": "win",
                    "best_discard": None,
                    "dealin_prob": 0.0,
                    "waits": [],
                })
                continue

            # Legal discards from hand_w (must clear void suit if any void tile is present).
            void_tiles = (
                [t for t in range(hero_void_idx * 9, (hero_void_idx + 1) * 9) if hand_w[t] > 0]
                if hero_void_idx is not None else []
            )
            discard_candidates = void_tiles if void_tiles else [t for t in range(27) if hand_w[t] > 0]
            tenpai_discards: list[tuple[int, int]] = []
            for d in discard_candidates:
                hand_w[d] -= 1
                if hero_void_idx is None or sum(hand_w[hero_void_idx * 9:(hero_void_idx + 1) * 9]) == 0:
                    wmask = _waits_for_melded_hand(hand_w, hero_void_idx, meld_after_t)
                    if wmask:
                        tenpai_discards.append((d, wmask))
                hand_w[d] += 1

            if tenpai_discards:
                tenpai_prob += p_draw
                # For each world where w is drawn, can Hero pick a 0-dealin tenpai discard?
                # Note: Hero observes `w` (NOT the hidden world), so Hero must pick ONE discard `d`
                # given `w`! Compute exact conditional deal-in risk of each tenpai discard `d` given `w`
                # so we evaluate Hero's REAL observable decision (no peeking at hidden opponent hands!).
                best_d = -1
                best_wmask = 0
                best_cond_dealin = 2.0
                for d, wmask in tenpai_discards:
                    cond_dealin = float((w_weights * ron_any[:, d]).sum()) / p_draw
                    if (
                        cond_dealin < best_cond_dealin - 1e-9
                        or (abs(cond_dealin - best_cond_dealin) <= 1e-9 and wmask.bit_count() > best_wmask.bit_count())
                    ):
                        best_cond_dealin = cond_dealin
                        best_d = d
                        best_wmask = wmask
                safe_tenpai_prob += p_draw * (1.0 - best_cond_dealin)
                draw_plan.append({
                    "draw": ttext(w),
                    "prob": round(p_draw, 4),
                    "outcome": "tenpai",
                    "best_discard": ttext(best_d),
                    "dealin_prob": round(best_cond_dealin, 4),
                    "waits": [ttext(t) for t in _indices(best_wmask)],
                })
            else:
                # No tenpai discard after drawing w: pick safest discard overall.
                best_d = min(
                    discard_candidates,
                    key=lambda d: float((w_weights * ron_any[:, d]).sum()) / p_draw,
                )
                best_cond_dealin = float((w_weights * ron_any[:, best_d]).sum()) / p_draw
                draw_plan.append({
                    "draw": ttext(w),
                    "prob": round(p_draw, 4),
                    "outcome": "unready",
                    "best_discard": ttext(best_d),
                    "dealin_prob": round(best_cond_dealin, 4),
                    "waits": [],
                })

        draw_plan.sort(key=lambda item: (-item["prob"], item["draw"]))
        results[f"{kong_kind}:{tile_code}"] = {
            "tile": tile_code,
            "kong_kind": kong_kind,
            "rob_kong_prob": round(rob_kong_prob, 6),
            "next_draw_zimo_prob": round(next_draw_zimo_prob, 6),
            "denies_last_wall": wall_total == 1,
            "kong_win_prob": round(kong_win_prob, 6),
            "post_kong_tenpai_prob": round(tenpai_prob, 6),
            "post_kong_safe_tenpai_prob": round(safe_tenpai_prob, 6),
            "draw_plan": draw_plan[:12],
        }
    return results


def _engine_melds(player: PlayerView) -> list[Meld]:
    out: list[Meld] = []
    for mv in player.melds:
        t = Tile.from_index(tidx(mv.tile))
        if mv.kind == "kong":
            out.append(Meld(MeldKind.KONG, (t, t, t, t), exposed=not mv.concealed, from_player=mv.from_seat))
        else:
            out.append(Meld(MeldKind.PONG, (t, t, t), exposed=True, from_player=mv.from_seat))
    return out


def _win_score(counts27: list[int], melds: list[Meld], win_tile_idx: int, *, self_draw: bool, config) -> float:
    trial = Hand(counts=list(counts27), melds=list(melds))
    trial.add(Tile.from_index(win_tile_idx))
    return float(calculate_fan(trial, WinContext(self_draw=self_draw), config).score_per_payer)


def _evaluate_legal_pong(
    public: PublicGameState,
    state: AssistantState,
    domains: list[_Domain],
    indices: np.ndarray,
    wall: np.ndarray,
    probs: np.ndarray,
    ron_counts: np.ndarray,
    weighted_dealin_prob: list[float],
) -> dict | None:
    """Exact 1v1 endgame EV comparison of PASS vs PONG (+ best discard).

    Captures exact turn-order draw counts, immediate discard safety (after genbutsu pruning),
    and post-draw defensive flexibility (e.g. converting 4 concealed tiles into a 1-tile
    jin-gou-diao single wait so Hero can hold any drawn opponent wait and stay safely tenpai!).
    """
    legal_pongs = [
        a for a in (public.legal_actions.value or ())
        if a.get("kind") == "pong" and a.get("tile")
    ]
    if not legal_pongs or state.pending_discard is None or not len(wall):
        return None
    wall_total = int(wall[0].sum())
    if wall_total <= 0 or wall_total > 12:
        return None
    live_pairs = [
        (d, ids) for d, ids in zip(domains, indices.T)
        if not d.player.won and not d.proven_unready
    ]
    if len(live_pairs) != 1:
        return None
    opp_domain, opp_ids = live_pairs[0]
    discarder, tile_code = state.pending_discard
    if discarder != opp_domain.player.seat:
        return None
    p_idx = tidx(tile_code)

    hero = state.players[state.perspective]
    hero_void_idx = _SUIT_TO_IDX.get(hero.void_suit) if hero.void_suit else None
    hero_counts = [0] * 27
    for tile in state.own_hand:
        hero_counts[tidx(tile)] += 1
    if hero_counts[p_idx] < 2:
        return None
    hero_melds = _engine_melds(hero)
    hero_meld_copies = _player_meld_copies(hero)
    rules = state.rule_config

    # Precompute opponent's exact zimo/ron/chajiao scores for each compatible opponent hand.
    opp_melds = _engine_melds(opp_domain.player)
    opp_masks_arr = np.asarray(opp_domain.waits, dtype=np.int64)
    opp_ron_cache: dict[int, float] = {}
    opp_zimo_cache: dict[int, float] = {}
    active_world_ids = np.flatnonzero(probs > 1e-12)
    if not len(active_world_ids):
        return None
    for hid in np.unique(opp_ids[active_world_ids]):
        wmask = int(opp_masks_arr[hid])
        h_counts = opp_domain.hands[hid].tolist()
        best_ron = 1.0
        best_zimo = 2.0
        for wt in _indices(wmask):
            rs = _win_score(h_counts, opp_melds, wt, self_draw=False, config=rules)
            zs = _win_score(h_counts, opp_melds, wt, self_draw=True, config=rules)
            if rs > best_ron:
                best_ron = rs
            if zs > best_zimo:
                best_zimo = zs
        opp_ron_cache[int(hid)] = best_ron
        opp_zimo_cache[int(hid)] = best_zimo

    opp_ron_w = np.array([opp_ron_cache[int(opp_ids[k])] for k in active_world_ids], dtype=np.float64)
    opp_zimo_w = np.array([opp_zimo_cache[int(opp_ids[k])] for k in active_world_ids], dtype=np.float64)
    opp_waits_w = opp_masks_arr[opp_ids[active_world_ids]]
    wall_w = wall[active_world_ids]
    probs_w = probs[active_world_ids]
    ron_any_w = ron_counts[active_world_ids] >= 1

    hero_draws_pass = (wall_total + 1) // 2
    opp_draws_pass = wall_total // 2
    opp_draws_pong = (wall_total + 1) // 2
    hero_draws_pong = wall_total // 2

    def _waits_mask(c27: list[int], melds_list: list[Meld], m_copies: tuple[int, ...]) -> int:
        if len(melds_list) >= 1:
            return _waits_for_melded_hand(c27, hero_void_idx, m_copies)
        h = Hand(counts=list(c27), melds=[])
        vs = None if hero.void_suit is None else Tile.from_index(_SUIT_TO_IDX[hero.void_suit] * 9).suit
        mask = 0
        for wt in ting_tiles(h, void_suit=vs):
            mask |= 1 << wt.index
        return mask

    def _eval_branch(
        c27: list[int],
        melds_list: list[Meld],
        m_copies: tuple[int, ...],
        hero_draws: int,
        opp_draws: int,
        imm_discard: int | None,
    ) -> tuple[float, float, float, int]:
        """Return `(ev, lose_prob, hold_safe_prob, waits_mask)` for one Hero state."""
        h_waits = _waits_mask(c27, melds_list, m_copies)
        is_tenpai = h_waits != 0
        h_zimo = {wt: _win_score(c27, melds_list, wt, self_draw=True, config=rules) for wt in _indices(h_waits)}
        h_ron = {wt: _win_score(c27, melds_list, wt, self_draw=False, config=rules) for wt in _indices(h_waits)}

        # Precompute Hero's best observable discard for each dangerous wall tile w Hero might draw
        # (w is an opponent wait in some world, and not a Hero win tile).
        best_resp_for_draw: dict[int, tuple[int, bool]] = {}
        active_tiles = [int(t) for t in np.flatnonzero(wall_w.any(axis=0))]
        for w in active_tiles:
            if (h_waits >> w) & 1:
                continue
            # Worlds where w is in wall AND w is opponent's wait (so Hero drawing w faces a dangerous tile)
            w_mask = (wall_w[:, w] > 0) & (((opp_waits_w >> w) & 1) != 0)
            if not w_mask.any():
                continue
            w_weights = probs_w * wall_w[:, w].astype(np.float64) * w_mask
            if float(w_weights.sum()) <= 1e-12:
                continue
            hand_w = list(c27)
            hand_w[w] += 1
            void_tiles = (
                [t for t in range(hero_void_idx * 9, (hero_void_idx + 1) * 9) if hand_w[t] > 0]
                if hero_void_idx is not None else []
            )
            cands = void_tiles if void_tiles else [t for t in range(27) if hand_w[t] > 0]
            best_d = cands[0]
            best_tenpai = False
            best_val = -1e18
            for d in cands:
                hand_w[d] -= 1
                d_tenpai = (
                    (hero_void_idx is None or sum(hand_w[hero_void_idx * 9:(hero_void_idx + 1) * 9]) == 0)
                    and _waits_mask(hand_w, melds_list, m_copies) != 0
                )
                hand_w[d] += 1
                dealin_k = ron_any_w[:, d]
                payoff_k = np.where(dealin_k, -opp_ron_w, 0.0 if d_tenpai else -opp_ron_w)
                val = float((w_weights * payoff_k).sum())
                if val > best_val + 1e-9 or (abs(val - best_val) <= 1e-9 and d_tenpai and not best_tenpai):
                    best_val = val
                    best_d = d
                    best_tenpai = d_tenpai
            best_resp_for_draw[w] = (best_d, best_tenpai)

        p_hero = hero_draws / float(wall_total)
        p_opp = opp_draws / float(wall_total)
        total_ev = 0.0
        total_lose = 0.0
        danger_draw_mass = 0.0
        hold_safe_mass = 0.0

        for idx_k in range(len(active_world_ids)):
            pk = float(probs_w[idx_k])
            if imm_discard is not None and ron_any_w[idx_k, imm_discard]:
                total_ev += pk * (-float(opp_ron_w[idx_k]))
                total_lose += pk
                continue
            ow = int(opp_waits_w[idx_k])
            crit_mask = h_waits | ow
            crit_tiles = [t for t in _indices(crit_mask) if wall_w[idx_k, t] > 0]
            crit_total = sum(int(wall_w[idx_k, t]) for t in crit_tiles)
            if crit_total == 0:
                if not is_tenpai:
                    total_ev += pk * (-float(opp_ron_w[idx_k]))
                    total_lose += pk
                continue
            for wt in crit_tiles:
                p_first = pk * (float(wall_w[idx_k, wt]) / float(crit_total))
                # Opponent draws first critical tile
                if (ow >> wt) & 1:
                    total_ev += p_first * p_opp * (-float(opp_zimo_w[idx_k]))
                    total_lose += p_first * p_opp
                else:
                    # Opponent draws Hero's wait (not opponent's wait); conservative half-ron expectation
                    total_ev += p_first * p_opp * (0.5 * h_ron.get(wt, 0.0))
                # Hero draws first critical tile
                if (h_waits >> wt) & 1:
                    total_ev += p_first * p_hero * h_zimo.get(wt, 0.0)
                else:
                    # Hero drew opponent's winning tile!
                    danger_draw_mass += p_first * p_hero
                    bd, bd_tenpai = best_resp_for_draw[wt]
                    if ron_any_w[idx_k, bd]:
                        total_ev += p_first * p_hero * (-float(opp_ron_w[idx_k]))
                        total_lose += p_first * p_hero
                    elif bd_tenpai:
                        hold_safe_mass += p_first * p_hero
                    else:
                        total_ev += p_first * p_hero * (-float(opp_ron_w[idx_k]))
                        total_lose += p_first * p_hero

        hold_safe_prob = (hold_safe_mass / danger_draw_mass) if danger_draw_mass > 1e-12 else 1.0
        return total_ev, total_lose, hold_safe_prob, h_waits

    pass_ev, pass_lose, pass_hold_safe, _ = _eval_branch(
        hero_counts, hero_melds, hero_meld_copies, hero_draws_pass, opp_draws_pass, None
    )

    # Evaluate every legal post-pong discard
    pong_counts = list(hero_counts)
    pong_counts[p_idx] -= 2
    pong_melds = list(hero_melds) + [
        Meld(MeldKind.PONG, (Tile.from_index(p_idx),) * 3, exposed=True, from_player=discarder)
    ]
    pong_m_copies = list(hero_meld_copies)
    pong_m_copies[p_idx] += 3
    pong_m_copies_t = tuple(pong_m_copies)

    void_tiles_after = (
        [t for t in range(hero_void_idx * 9, (hero_void_idx + 1) * 9) if pong_counts[t] > 0]
        if hero_void_idx is not None else []
    )
    pong_discards = void_tiles_after if void_tiles_after else [t for t in range(27) if pong_counts[t] > 0]
    options: list[dict] = []
    for d in pong_discards:
        c_after = list(pong_counts)
        c_after[d] -= 1
        ev_d, lose_d, hold_d, wmask_d = _eval_branch(
            c_after, pong_melds, pong_m_copies_t, hero_draws_pong, opp_draws_pong, d
        )
        options.append({
            "discard": ttext(d),
            "ev": round(ev_d, 4),
            "lose_prob": round(lose_d, 4),
            "hold_safe_prob": round(hold_d, 4),
            "imm_dealin_prob": round(float(weighted_dealin_prob[d]), 6),
            "keeps_tenpai": wmask_d != 0,
            "waits": [ttext(t) for t in _indices(wmask_d)],
        })
    if not options:
        return None
    options.sort(key=lambda item: (-item["ev"], item["imm_dealin_prob"], item["discard"]))
    best = options[0]
    return {
        "tile": tile_code,
        "pass_ev": round(pass_ev, 4),
        "pong_ev": best["ev"],
        "delta_ev": round(best["ev"] - pass_ev, 4),
        "best_discard": best["discard"],
        "best_discard_dealin_prob": best["imm_dealin_prob"],
        "best_discard_keeps_tenpai": best["keeps_tenpai"],
        "best_discard_waits": best["waits"],
        "pass_lose_prob": round(pass_lose, 4),
        "pong_lose_prob": best["lose_prob"],
        "pass_hold_safe_prob": round(pass_hold_safe, 4),
        "pong_hold_safe_prob": best["hold_safe_prob"],
        "hero_draws_pass": hero_draws_pass,
        "hero_draws_pong": hero_draws_pong,
        "options": options,
    }


def _isolated_suit_analysis(
    state: AssistantState,
    supply: np.ndarray,
) -> list[dict]:
    """Exact <1ms single-suit conservation check when two opponents are void in the same suit.

    Even when 3 live opponents have too many combined worlds for full joint enumeration,
    if two opponents share a void suit S, only the single remaining live opponent + wall can
    hold suit S. This immediately proves:
      - `impossible_insufficient_tiles` when unseen(S) < opp.hidden_count (cannot be pure S);
      - `pure_zero_wall_outs` when unseen(S) == opp.hidden_count (pure S leaves 0 wall tiles,
        e.g. `13 < 14`, plus exact pure-S waits & max fan if they really are pure S!);
      - `pure_unready` when unseen(S) <= opp.hidden_count + 3 yet 0 pure-S tenpai hands exist;
      - `pure_bounded` when 1 <= unseen(S) - opp.hidden_count <= 3 (exact pure-S wait distribution).
    """
    opponents = state.opponents()
    if len(opponents) != 3:
        return []
    rules = state.rule_config
    results: list[dict] = []
    for suit_code, s_idx in _SUIT_TO_IDX.items():
        void_opps = [p for p in opponents if p.void_suit == suit_code]
        non_void_opps = [p for p in opponents if p.void_suit != suit_code]
        if len(void_opps) != 2 or len(non_void_opps) != 1:
            continue
        target = non_void_opps[0]
        if target.won:
            continue
        # If target already exposed a meld outside suit_code, target is obviously not pure suit_code.
        if any(m.tile[-1] != suit_code for m in target.melds):
            continue
        suit_counts = [int(supply[s_idx * 9 + r]) for r in range(9)]
        unseen_total = sum(suit_counts)
        hidden = target.hidden_count
        void_seats = [p.seat for p in void_opps]
        if unseen_total < hidden:
            results.append({
                "seat": target.seat,
                "suit": suit_code,
                "void_seats": void_seats,
                "unseen_suit_count": unseen_total,
                "target_hidden_count": hidden,
                "pure_suit_possible": False,
                "pure_suit_status": "impossible_insufficient_tiles",
                "pure_suit_wall_outs": 0,
                "pure_suit_waits": [],
                "pure_suit_max_fan": 0,
                "pure_suit_dealin_prob": {},
            })
            continue
        slack = unseen_total - hidden
        if slack > 3:
            continue

        # Enumerate all exact pure-suit hands of size `hidden` drawn from `suit_counts` (slack in 0..3).
        target_melds = _engine_melds(target)
        vs = None if target.void_suit is None else Tile.from_index(_SUIT_TO_IDX[target.void_suit] * 9).suit
        active_ranks = [r for r in range(9) if suit_counts[r] > 0]
        drop_combos: list[list[int]] = []

        def _enum_drops(pos: int, rem_drop: int, cur: list[int]) -> None:
            if rem_drop == 0:
                drop_combos.append(cur.copy())
                return
            if pos == len(active_ranks):
                return
            r = active_ranks[pos]
            for take in range(min(suit_counts[r], rem_drop) + 1):
                cur[r] = take
                _enum_drops(pos + 1, rem_drop - take, cur)
            cur[r] = 0

        _enum_drops(0, slack, [0] * 9)

        total_weight = 0.0
        wait_weights: dict[int, float] = {}
        max_fan = 0
        tenpai_hands = 0
        for dropped in drop_combos:
            kept9 = [suit_counts[r] - dropped[r] for r in range(9)]
            c27 = [0] * 27
            for r in range(9):
                c27[s_idx * 9 + r] = kept9[r]
            h = Hand(counts=c27, melds=list(target_melds))
            ws = [wt.index for wt in ting_tiles(h, void_suit=vs) if wt.index // 9 == s_idx]
            if not ws:
                continue
            tenpai_hands += 1
            # Hypergeometric multiplicity: prod_r C(suit_counts[r], dropped[r])
            mult = 1.0
            for r in range(9):
                n, k = suit_counts[r], dropped[r]
                if k == 1:
                    mult *= n
                elif k == 2:
                    mult *= n * (n - 1) / 2.0
                elif k == 3:
                    mult *= n * (n - 1) * (n - 2) / 6.0
            total_weight += mult
            for wt in ws:
                wait_weights[wt] = wait_weights.get(wt, 0.0) + mult
                trial = Hand(counts=list(c27), melds=list(target_melds))
                trial.add(Tile.from_index(wt))
                fan = calculate_fan(trial, WinContext(self_draw=False), rules).fan
                if fan > max_fan:
                    max_fan = fan

        if tenpai_hands == 0:
            status = "pure_unready"
            dealin_map = {}
            waits_list = []
        else:
            status = "pure_zero_wall_outs" if slack == 0 else "pure_bounded"
            dealin_map = {
                ttext(wt): round(w / total_weight, 4)
                for wt, w in sorted(wait_weights.items(), key=lambda kv: (-kv[1], kv[0]))
            }
            waits_list = [ttext(wt) for wt in sorted(wait_weights)]

        results.append({
            "seat": target.seat,
            "suit": suit_code,
            "void_seats": void_seats,
            "unseen_suit_count": unseen_total,
            "target_hidden_count": hidden,
            "pure_suit_possible": tenpai_hands > 0,
            "pure_suit_status": status,
            "pure_suit_wall_outs": slack,
            "pure_suit_tenpai_hands": tenpai_hands,
            "pure_suit_waits": waits_list,
            "pure_suit_max_fan": max_fan,
            "pure_suit_dealin_prob": dealin_map,
        })
    return results


def _suspected_pure_suit_scenarios(
    public: PublicGameState,
    state: AssistantState,
    players: list[PlayerView],
    supply: np.ndarray,
    mandatory: np.ndarray,
    free: np.ndarray,
) -> list[dict]:
    """Conditional exact pure-suit analysis for live opponents whose public river & melds strongly
    indicate a flush (清一色), even when their declared void_suit only excludes one of the other two suits.

    For example, when Upper declared void=T, exposed 9W*3, and discarded 1B..4B with 0 WAN discards,
    this runs <1ms exact pure-WAN deduction and immediately detects:
      - `pure_unready` + exact `pong_into_tenpai_prob` / `pong_traps` (e.g. 2W 100% -> waits 3W/6W!);
      - `impossible_insufficient_tiles` when unseen(S) < hidden_count;
      - `pure_tenpai` / `pure_zero_wall_outs` with exact pure-S waits, max fan, and deal-in distribution.
    """
    rules = state.rule_config
    self_genbutsu_masks, _ = _self_genbutsu_and_passed_masks(public, state)
    results: list[dict] = []
    for idx, player in enumerate(players):
        if player.won or not player.void_suit:
            continue
        other_suits = [s for s in ("W", "T", "B") if s != player.void_suit]
        if len(other_suits) != 2:
            continue
        discards = player.discards
        for suit_code in other_suits:
            non_target_suit = other_suits[1] if other_suits[0] == suit_code else other_suits[0]
            if any(m.tile[-1] != suit_code for m in player.melds):
                continue
            s_melds = sum(1 for m in player.melds if m.tile[-1] == suit_code)
            s_discards = sum(1 for t in discards if t[-1] == suit_code)
            other_discards = sum(1 for t in discards if t[-1] == non_target_suit)
            # Strong public evidence of pure suit_code (no hidden information used):
            strong_clean = other_discards >= 3 and s_discards == 0 and (s_melds >= 1 or other_discards >= 5)
            strong_meld = other_discards >= 4 and s_discards <= 1 and s_melds >= 1
            if not (strong_clean or strong_meld):
                continue
            # Also skip if player's swap mandatory floor already contains a tile outside suit_code
            s_idx = _SUIT_TO_IDX[suit_code]
            floor_p = mandatory[idx]
            if any(int(floor_p[t]) > 0 for t in range(27) if t // 9 != s_idx):
                continue

            confidence = min(
                0.96,
                0.68 + 0.08 * min(2, s_melds) + 0.04 * min(4, max(0, other_discards - 2)) - 0.10 * s_discards,
            )
            avail = free + floor_p
            suit_counts = [int(avail[s_idx * 9 + r]) for r in range(9)]
            floor_s = [int(floor_p[s_idx * 9 + r]) for r in range(9)]
            unseen_total = sum(suit_counts)
            hidden = player.hidden_count
            if unseen_total < hidden:
                results.append({
                    "seat": player.seat,
                    "suit": suit_code,
                    "other_suit": non_target_suit,
                    "other_suit_discards": other_discards,
                    "target_suit_discards": s_discards,
                    "target_suit_melds": s_melds,
                    "pure_confidence": round(confidence, 3),
                    "unseen_suit_count": unseen_total,
                    "target_hidden_count": hidden,
                    "pure_suit_status": "impossible_insufficient_tiles",
                    "pure_suit_waits": [],
                    "pure_suit_max_fan": 0,
                    "pure_suit_dealin_prob": {},
                    "pong_into_tenpai_prob": [0.0] * 27,
                    "pong_traps": [],
                })
                continue

            slack = unseen_total - hidden
            if slack > 3:
                continue

            # Enumerate all exact pure-suit hands respecting swap floors
            extra_caps = [suit_counts[r] - floor_s[r] for r in range(9)]
            active_ranks = [r for r in range(9) if extra_caps[r] > 0]
            drop_combos: list[list[int]] = []

            def _enum_drops(pos: int, rem_drop: int, cur: list[int]) -> None:
                if rem_drop == 0:
                    drop_combos.append(cur.copy())
                    return
                if pos == len(active_ranks):
                    return
                r = active_ranks[pos]
                for take in range(min(extra_caps[r], rem_drop) + 1):
                    cur[r] = take
                    _enum_drops(pos + 1, rem_drop - take, cur)
                cur[r] = 0

            _enum_drops(0, slack, [0] * 9)

            target_melds = _engine_melds(player)
            meld_copies = _player_meld_copies(player)
            vs = Tile.from_index(_SUIT_TO_IDX[player.void_suit] * 9).suit
            gmask = self_genbutsu_masks.get(player.seat, 0)

            tenpai_weight = 0.0
            unready_weight = 0.0
            wait_weights: dict[int, float] = {}
            pong_weights = [0.0] * 27
            pong_post_waits: dict[int, int] = {}
            tenpai_hands = 0
            max_fan = 0

            for dropped in drop_combos:
                kept9 = [suit_counts[r] - dropped[r] for r in range(9)]
                c27 = [0] * 27
                for r in range(9):
                    c27[s_idx * 9 + r] = kept9[r]
                mult = 1.0
                for r in range(9):
                    n, k = extra_caps[r], dropped[r]
                    if k == 1:
                        mult *= n
                    elif k == 2:
                        mult *= n * (n - 1) / 2.0
                    elif k == 3:
                        mult *= n * (n - 1) * (n - 2) / 6.0

                h = Hand(counts=c27, melds=list(target_melds))
                ws = [wt.index for wt in ting_tiles(h, void_suit=vs) if wt.index // 9 == s_idx]
                wmask_all = sum(1 << wt for wt in ws)
                if ws and (not gmask or (wmask_all & gmask) == 0):
                    tenpai_hands += 1
                    tenpai_weight += mult
                    for wt in ws:
                        wait_weights[wt] = wait_weights.get(wt, 0.0) + mult
                        trial = Hand(counts=list(c27), melds=list(target_melds))
                        trial.add(Tile.from_index(wt))
                        fan = calculate_fan(trial, WinContext(self_draw=False), rules).fan
                        if fan > max_fan:
                            max_fan = fan
                elif not ws:
                    unready_weight += mult
                    pmask, pwaits = _pong_into_tenpai_info(
                        np.asarray(c27, dtype=np.uint8), player.void_suit, meld_copies
                    )
                    for ti in _indices(pmask):
                        pong_weights[ti] += mult
                        pong_post_waits[ti] = pong_post_waits.get(ti, 0) | pwaits.get(ti, 0)

            if tenpai_hands == 0:
                status = "pure_unready"
                dealin_map: dict[str, float] = {}
                waits_list: list[str] = []
                pong_probs = [
                    round(w / unready_weight, 6) if unready_weight > 0.0 else 0.0
                    for w in pong_weights
                ]
                traps = [
                    {
                        "seat": player.seat,
                        "tile": ttext(ti),
                        "prob": round(p_val, 4),
                        "post_waits": [ttext(w) for w in _indices(pong_post_waits.get(ti, 0))],
                    }
                    for ti, p_val in enumerate(pong_probs)
                    if p_val > 0.0
                ]
                traps.sort(key=lambda item: (-item["prob"], item["tile"]))
            else:
                status = "pure_zero_wall_outs" if slack == 0 else "pure_tenpai"
                dealin_map = {
                    ttext(wt): round(w / tenpai_weight, 4)
                    for wt, w in sorted(wait_weights.items(), key=lambda kv: (-kv[1], kv[0]))
                }
                waits_list = [ttext(wt) for wt in sorted(wait_weights)]
                pong_probs = [0.0] * 27
                traps = []

            results.append({
                "seat": player.seat,
                "suit": suit_code,
                "other_suit": non_target_suit,
                "other_suit_discards": other_discards,
                "target_suit_discards": s_discards,
                "target_suit_melds": s_melds,
                "pure_confidence": round(confidence, 3),
                "unseen_suit_count": unseen_total,
                "target_hidden_count": hidden,
                "pure_suit_status": status,
                "pure_suit_tenpai_hands": tenpai_hands,
                "pure_suit_waits": waits_list,
                "pure_suit_max_fan": max_fan,
                "pure_suit_dealin_prob": dealin_map,
                "pong_into_tenpai_prob": pong_probs,
                "pong_traps": traps,
            })
    return results


def _attach_aux(res: dict, isolated_suits: list[dict], pure_scenarios: list[dict]) -> dict:
    if isolated_suits:
        res["isolated_suits"] = isolated_suits
    if pure_scenarios:
        res["pure_suit_scenarios"] = pure_scenarios
    return res


def _summary(
    public: PublicGameState,
    state: AssistantState,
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
    self_genbutsu_masks, passed_wait_masks = _self_genbutsu_and_passed_masks(public, state)
    probs, prior_probs = _world_probabilities(
        domains,
        indices,
        wall,
        discard_contexts_by_seat=discard_contexts_by_seat,
        self_genbutsu_masks=self_genbutsu_masks,
        passed_wait_masks=passed_wait_masks,
        use_behavioral_likelihood=use_behavioral_likelihood,
    )
    suits = wall.reshape(-1, 3, 9).sum(axis=2)
    in_wall = (wall > 0) @ (1 << np.arange(27, dtype=np.int64))
    bit_positions = np.arange(27, dtype=np.int64)[None, :]
    ron_counts = np.zeros((len(indices), 27), dtype=np.int8)
    pong_trap_counts = np.zeros((len(indices), 27), dtype=np.int8)
    dealin_by_seat: dict[str, list[float]] = {}
    expected_cost_total = np.zeros(27, dtype=np.float64)
    expected_cost_by_seat: dict[str, list[float]] = {}
    draw_win_prob_by_seat: dict[str, float] = {}
    pong_into_tenpai_by_seat: dict[str, list[float]] = {}
    pong_traps: list[dict] = []
    proven_unready_seats: list[int] = []
    wall_total = int(wall[0].sum()) if len(wall) else 0
    seats = []
    for domain, ids in zip(domains, indices.T):
        distinct = np.unique(ids)
        readiness = "won" if domain.player.won else ("proven_unready" if domain.proven_unready else "assumed_tenpai")
        seat = {
            "seat": domain.player.seat,
            "won": domain.player.won,
            "readiness": readiness,
            "tenpai_possible": not domain.proven_unready,
            "independent": len(domain.hands),
            "compatible": len(distinct),
        }
        if domain.proven_unready:
            proven_unready_seats.append(domain.player.seat)
            dealin_by_seat[str(domain.player.seat)] = [0.0] * 27
            draw_win_prob_by_seat[str(domain.player.seat)] = 0.0
            seat["wait_groups"] = 0
            seat["no_wall_outs"] = len(indices)
            seat["waits"] = []
            # Exact pong-into-tenpai probability across compatible unready hands.
            meld_copies = _player_meld_copies(domain.player)
            hand_pong_masks = np.zeros(len(domain.hands), dtype=np.int64)
            waits_by_tile: dict[int, int] = {}
            for hid in distinct:
                pmask, pwaits = _pong_into_tenpai_info(domain.hands[hid], domain.player.void_suit, meld_copies)
                hand_pong_masks[hid] = pmask
                for t_idx, wmask in pwaits.items():
                    waits_by_tile[t_idx] = waits_by_tile.get(t_idx, 0) | wmask
            world_pmasks = hand_pong_masks[ids]
            phits = ((world_pmasks[:, None] >> bit_positions) & 1).astype(np.int8)
            pong_trap_counts += phits
            seat_pong_probs = [round(float(v), 6) for v in (probs @ phits)]
            pong_into_tenpai_by_seat[str(domain.player.seat)] = seat_pong_probs
            for t_idx, p_val in enumerate(seat_pong_probs):
                if p_val > 0.0:
                    pong_traps.append({
                        "seat": domain.player.seat,
                        "tile": ttext(t_idx),
                        "prob": round(float(p_val), 4),
                        "post_waits": [ttext(w) for w in _indices(waits_by_tile.get(t_idx, 0))],
                    })
        elif not domain.player.won:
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

            if wall_total > 0:
                winning_wall_copies = (wall.astype(np.float64) * hits).sum(axis=1)
                draw_win_prob_by_seat[str(domain.player.seat)] = round(
                    float(probs @ (winning_wall_copies / float(wall_total))), 6
                )
            else:
                draw_win_prob_by_seat[str(domain.player.seat)] = 0.0
            groups = Counter(int(m) for m in masks[distinct])
            seat["wait_groups"] = len(groups)
            seat["no_wall_outs"] = int(np.count_nonzero((world_masks & in_wall) == 0))
            seat["waits"] = [
                {"tiles": [ttext(t) for t in _indices(m)], "hands": count}
                for m, count in sorted(groups.items(), key=lambda item: (-item[1], item[0]))
            ]
        seats.append(seat)

    next_draw_seat = next(
        (
            (state.perspective + offset) % 4
            for offset in (1, 2, 3)
            if not state.players[(state.perspective + offset) % 4].won
        ),
        None,
    )
    next_draw_zimo_prob = (
        float(draw_win_prob_by_seat.get(str(next_draw_seat), 0.0))
        if next_draw_seat is not None else 0.0
    )

    weighted_wall_prob = [round(float(v), 6) for v in (probs @ (wall > 0).astype(np.float64))]
    expected_wall_copies = [round(float(v), 6) for v in (probs @ wall.astype(np.float64))]
    weighted_dealin_prob = [round(float(v), 6) for v in (probs @ (ron_counts >= 1).astype(np.float64))]
    weighted_multi_ron_prob = [round(float(v), 6) for v in (probs @ (ron_counts >= 2).astype(np.float64))]
    expected_dealin_cost = [round(float(v), 6) for v in expected_cost_total]
    pong_into_tenpai_prob = [round(float(v), 6) for v in (probs @ (pong_trap_counts >= 1).astype(np.float64))]
    pong_traps.sort(key=lambda item: (-item["prob"], item["seat"], item["tile"]))
    kong_lookahead = _evaluate_legal_kongs(
        public, state, wall, probs, ron_counts, weighted_dealin_prob, next_draw_zimo_prob
    )
    pong_lookahead = _evaluate_legal_pong(
        public, state, domains, indices, wall, probs, ron_counts, weighted_dealin_prob
    )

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
        "draw_win_prob_by_seat": draw_win_prob_by_seat,
        "next_draw_seat": next_draw_seat,
        "next_draw_zimo_prob": round(next_draw_zimo_prob, 6),
        "proven_unready_seats": proven_unready_seats,
        "pong_into_tenpai_prob": pong_into_tenpai_prob,
        "pong_into_tenpai_by_seat": pong_into_tenpai_by_seat,
        "pong_traps": pong_traps,
        "kong_lookahead": kong_lookahead,
        "pong_lookahead": pong_lookahead,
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
    unconditional_caps = [
        _tighten_unconditional_caps(players, supply, mandatory, free, idx)
        for idx in range(len(players))
    ]
    isolated_suits = _isolated_suit_analysis(state, supply)
    pure_scenarios = _suspected_pure_suit_scenarios(public, state, players, supply, mandatory, free)
    proven_unready_indices: set[int] = set()
    try:
        domains: list[_Domain] = []
        for idx, (player, floor, cap) in enumerate(zip(players, mandatory, unconditional_caps)):
            domain = _domain(state, player, cap, floor, limits)
            if not len(domain.hands):
                if player.won:
                    return _attach_aux({"status": "no_match"}, isolated_suits, pure_scenarios)
                proven_unready_indices.add(idx)
            domains.append(domain)

        # If a live seat has tenpai candidates individually, verify it can still coexist with
        # observed already-won seats (which are facts, not assumptions).
        won_domains = [d for d in domains if d.player.won and len(d.hands) > 0]
        if won_domains and not proven_unready_indices:
            indices = _join(domains, supply, limits)
            if not len(indices):
                for idx, d in enumerate(domains):
                    if not d.player.won and not _compatible_with_won_seats(d, won_domains, supply):
                        proven_unready_indices.add(idx)
                if not proven_unready_indices:
                    return _attach_aux({"status": "no_match"}, isolated_suits, pure_scenarios)
        elif not proven_unready_indices:
            indices = _join(domains, supply, limits)
            if not len(indices):
                return _attach_aux({"status": "no_match"}, isolated_suits, pure_scenarios)

        if proven_unready_indices:
            # Replace proven-unready live domains with their general concealed-hand domains so we can
            # still compute exact wall distributions, other live seats' waits, and pong-into-tenpai traps.
            try:
                for idx in sorted(proven_unready_indices):
                    domains[idx] = _enumerate_unready_domain(
                        players[idx], unconditional_caps[idx], mandatory[idx], limits
                    )
                    if not len(domains[idx].hands):
                        raise _Limit("unready_void_held")
                indices = _join(domains, supply, limits)
                if not len(indices):
                    raise _Limit("unready_join_empty")
            except _Limit:
                # Even if full unready joint enumeration exceeds budget or the unready player still
                # holds a void-suit tile, never discard the mathematically proven unready fact!
                unready_seats = [players[idx].seat for idx in sorted(proven_unready_indices)]
                return _attach_aux({
                    "status": "unready_detected",
                    "proven_unready_seats": unready_seats,
                    "seats": [
                        {
                            "seat": players[idx].seat,
                            "won": players[idx].won,
                            "readiness": (
                                "won" if players[idx].won
                                else ("proven_unready" if idx in proven_unready_indices else "assumed_tenpai")
                            ),
                            "tenpai_possible": idx not in proven_unready_indices,
                            "independent": 0 if idx in proven_unready_indices else len(domains[idx].hands),
                            "compatible": 0,
                        }
                        for idx in range(len(players))
                    ],
                    "pong_into_tenpai_prob": [0.0] * 27,
                    "pong_into_tenpai_by_seat": {},
                    "pong_traps": [],
                }, isolated_suits, pure_scenarios)
    except _Limit as exc:
        return _attach_aux({"status": "limit", "reason": str(exc), "limit": limits.worlds}, isolated_suits, pure_scenarios)
    ev_rows = analyze_opponent_discard_evidence(public) if limits.use_behavioral_likelihood else ()
    contexts_by_seat = {row.player_id: row.discard_contexts for row in ev_rows if row.discard_contexts}
    context_fan = int(state.draw_after_kong) + int(state.draw_was_last)
    out = _summary(
        public,
        state,
        domains,
        supply,
        indices,
        discard_contexts_by_seat=contexts_by_seat,
        use_behavioral_likelihood=limits.use_behavioral_likelihood,
        rule_config=state.rule_config,
        context_fan=context_fan,
    )
    return _attach_aux(out, isolated_suits, pure_scenarios)
