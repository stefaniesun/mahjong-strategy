"""System 2: Belief-Guided Paired-World Rollout Search (慢思考推演) for TileSeqNet (v7 / v8).

Zero information leakage:
- Consumes ONLY public table state + viewer's own hand + the neural network's calibrated
  public Oracle beliefs (`tile_loc_prob`, `opp_tenpai_prob`, `opp_pure_prob`, `dealin_prob`).
- Never reads hidden opponent hands, hidden wall order, hidden mid-hand win payouts, or
  opponent `passed_hu_lock`.
- Triggers ONLY on high-leverage / uncertain turns (win-vs-pass greed checks, claim choices,
  uncertain discards, endgame high-risk discards); skips routine turns with 0 rollout cost.
- Evaluates top-M candidate actions over K paired Common-Random-Number (CRN) determinized
  worlds with structured tenpai-aware opponent hand synthesis, then applies a conservative
  paired-LCB + prior-regularized decision rule so Monte Carlo noise never degrades strong
  neural intuition.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from assistant.recorder import PublicRecorder
from engine.actions import Action, ActionKind
from engine.config import RuleConfig, active_rule_config
from engine.game import Game
from engine.gang import GangKind, GangRecord
from engine.hand import Hand
from engine.meld import Meld, MeldKind
from engine.state import GameState, PendingDiscard, PendingRobKong
from engine.tiles import SUITS, Suit, Tile, tile_to_str
from engine.win_check import can_win
from play.session import next_actor
from policies.shanten import shanten, useful_tiles
from policies.tile_seq_policy import (
    TileSeqPolicy,
    encode_v7_from_game,
    encode_v8_from_game,
    engine_action_to_index,
)


_STR_TO_IDX: dict[str, int] = {tile_to_str(Tile.from_index(i)): i for i in range(27)}


@dataclass(frozen=True)
class SearchConfig:
    num_worlds: int = 24
    max_candidates: int = 3
    min_cand_prob: float = 0.06
    trigger_top1_prob: float = 0.85
    max_uncertain_wall: int = 24  # only search routine uncertain discards once wall <= this (skip noisy early game)
    trigger_endgame_wall: int = 24
    trigger_endgame_top1_prob: float = 0.95
    trigger_endgame_dealin: float = 0.08
    trigger_claim_prob: float = 0.95
    trigger_win_prob: float = 0.85    # never override >85%-confident WIN/PASS decisions
    max_win_search_wall: int = 20     # only search win-vs-greed in late game where full-neural reaches exact end (0 V_leaf bias)
    always_search_win_choice: bool = False
    rollout_mode: str = "neural"  # "neural" (batched self-model + V leaf), "hybrid", or "full"
    max_plies: int = 4            # 1 complete 4-player neural table cycle + V leaf
    endgame_full_wall: int = 12   # in neural mode, allow 2x plies when wall <= this
    prior_weight: float = 0.15    # PUCT-style log-prior regularizer (pts per nat)
    z_guard: float = 0.60         # conservative paired-SE guard
    min_lcb_gain: float = 0.12    # minimum LCB EV gain (pts) required to override neural top-1
    seed: int = 0


def _public_kong_balance(state: GameState, seat: int) -> int:
    bal = 0
    for gr in state.gang_records:
        if gr.refunded:
            continue
        tot = 0
        for payer, amt in gr.payments:
            if payer == seat:
                bal -= int(amt)
            if gr.gang_player == seat:
                bal += int(amt)
            tot += int(amt)
        for winner in gr.transferred_to:
            if gr.gang_player == seat:
                bal -= tot
            if winner == seat:
                bal += tot
    return bal


def _public_unseen_pool(state: GameState, viewer: int) -> tuple[list[int], dict[int, int], int]:
    """Compute exact unseen tile counts `[27]`, opponent hand sizes, and pinned rob-kong tile.

    Strictly public: reads only `hands[viewer]`, `hands[p].size`, `hands[p].melds`,
    `rivers`, `win_records[p].tile`, and `pending_rob_kong`.
    """
    visible = [0] * 27
    vc = state.hands[viewer].counts
    for t in range(27):
        visible[t] += int(vc[t])

    opp_need: dict[int, int] = {}
    for p in range(4):
        if p != viewer:
            opp_need[p] = int(state.hands[p].size)
        for m in state.hands[p].melds:
            for mt in m.tiles:
                visible[mt.index] += 1
        for rt in state.rivers[p]:
            visible[rt.index] += 1

    for p in range(4):
        wr = state.win_records[p]
        if wr is not None and wr.tile is not None and p != viewer:
            visible[wr.tile.index] = min(4, visible[wr.tile.index] + 1)

    pool = [max(0, 4 - visible[t]) for t in range(27)]
    rob_pin_seat = -1
    if state.pending_rob_kong is not None and state.pending_rob_kong.kong_player != viewer:
        rob_pin_seat = state.pending_rob_kong.kong_player
    return pool, opp_need, rob_pin_seat


def _weighted_pick_index(weights: list[float], rng: random.Random) -> int:
    tot = sum(weights)
    if tot <= 0.0:
        return -1
    r = rng.random() * tot
    acc = 0.0
    last_pos = -1
    for i, w in enumerate(weights):
        if w > 0.0:
            last_pos = i
            acc += w
            if r <= acc:
                return i
    return last_pos


def _sample_tenpai_hand(
    pool: list[int],
    need: int,
    void_suit_idx: int | None,
    tile_w: np.ndarray,
    dealin_w: np.ndarray,
    forbidden_waits: set[int],
    pure_suit_idx: int | None,
    rng: random.Random,
    pinned_tile: int | None = None,
) -> list[int] | None:
    """Fast structured sampler for a REAL legal tenpai hand (`need in {1,4,7,10,13}`).

    Draws `(need - 1) // 3` complete melds + 1 waiting proto-meld from `pool` weighted by
    `tile_w` and `dealin_w`, obeying `void_suit_idx` and `forbidden_waits`.
    Returns list of tile indices (length `need`) on success, or `None` if infeasible.
    """
    if need <= 0 or need % 3 != 1:
        return None
    n_melds = (need - 1) // 3
    allowed_suits = (
        [pure_suit_idx]
        if pure_suit_idx is not None and pure_suit_idx != void_suit_idx
        else [s for s in range(3) if s != void_suit_idx]
    )
    if not allowed_suits:
        return None

    for _attempt in range(3):
        rem = list(pool)
        chosen: list[int] = []
        if pinned_tile is not None:
            if rem[pinned_tile] <= 0 or (pinned_tile // 9) not in allowed_suits:
                return None
            # Pinned tile only happens during pending_rob_kong where need % 3 == 2, so this branch is defensive.
            rem[pinned_tile] -= 1
            chosen.append(pinned_tile)

        # 1. Sample 1 waiting tile `w_tile` (weighted by dealin_w + tile_w) and form a waiting shape for it
        # Wait types:
        #   - need == 1: single tanki wait -> hold [w_tile] (requires rem[w_tile] >= 1)
        #   - need >= 4: either tanki (hold [w_tile] + n_melds melds) OR
        #     shanpon/ryanmen/kanchan/penchan wait + 1 pair + (n_melds - 1) melds.
        wait_cands: list[tuple[tuple[int, ...], float]] = []
        for s in allowed_suits:
            base = s * 9
            for r in range(9):
                wt = base + r
                if wt in forbidden_waits:
                    continue
                dw = float(dealin_w[wt]) + 0.03
                # Tanki wait: hold [wt] (1 tile)
                if rem[wt] >= 1:
                    wait_cands.append(((wt,), dw * (float(tile_w[wt]) + 0.05) * (1.5 if need == 1 else 0.45)))
                if need >= 4:
                    # Ryanmen / Penchan / Kanchan 2-tile proto-meld completing on `wt`
                    # (a) [wt-2, wt-1] -> wait wt
                    if r >= 2 and rem[wt - 2] >= 1 and rem[wt - 1] >= 1:
                        score = dw * (float(tile_w[wt - 2]) + 0.05) * (float(tile_w[wt - 1]) + 0.05)
                        wait_cands.append(((wt - 2, wt - 1), score * 1.4))
                    # (b) [wt+1, wt+2] -> wait wt
                    if r <= 6 and rem[wt + 1] >= 1 and rem[wt + 2] >= 1:
                        score = dw * (float(tile_w[wt + 1]) + 0.05) * (float(tile_w[wt + 2]) + 0.05)
                        wait_cands.append(((wt + 1, wt + 2), score * 1.4))
                    # (c) [wt-1, wt+1] -> kanchan wait wt
                    if 1 <= r <= 7 and rem[wt - 1] >= 1 and rem[wt + 1] >= 1:
                        score = dw * (float(tile_w[wt - 1]) + 0.05) * (float(tile_w[wt + 1]) + 0.05)
                        wait_cands.append(((wt - 1, wt + 1), score * 0.9))
                    # (d) Shanpon pair [wt, wt] -> wait wt
                    if rem[wt] >= 2:
                        score = dw * ((float(tile_w[wt]) + 0.05) ** 2)
                        wait_cands.append(((wt, wt), score * 1.1))

        if not wait_cands:
            continue

        pick_i = _weighted_pick_index([w for _, w in wait_cands], rng)
        if pick_i < 0:
            continue
        proto = wait_cands[pick_i][0]
        ok = True
        for t in proto:
            if rem[t] <= 0:
                ok = False
                break
            rem[t] -= 1
            chosen.append(t)
        if not ok:
            continue

        # If proto has 2 tiles, we also need 1 pair (2 tiles) + (n_melds - 1) complete melds
        melds_left = n_melds
        if len(proto) == 2:
            melds_left = n_melds - 1
            pair_cands: list[tuple[int, float]] = []
            for s in allowed_suits:
                base = s * 9
                for r in range(9):
                    t = base + r
                    if rem[t] >= 2:
                        pair_cands.append((t, (float(tile_w[t]) + 0.05) ** 2))
            if not pair_cands:
                continue
            pi = _weighted_pick_index([w for _, w in pair_cands], rng)
            if pi < 0:
                continue
            pt = pair_cands[pi][0]
            rem[pt] -= 2
            chosen.extend((pt, pt))

        # 2. Sample `melds_left` complete melds (sequences or triplets)
        for _ in range(melds_left):
            meld_cands: list[tuple[tuple[int, int, int], float]] = []
            for s in allowed_suits:
                base = s * 9
                for r in range(9):
                    t = base + r
                    if rem[t] >= 3:
                        meld_cands.append(((t, t, t), (float(tile_w[t]) + 0.05) ** 3 * 1.2))
                    if r <= 6 and rem[t] >= 1 and rem[t + 1] >= 1 and rem[t + 2] >= 1:
                        w_seq = (
                            (float(tile_w[t]) + 0.05)
                            * (float(tile_w[t + 1]) + 0.05)
                            * (float(tile_w[t + 2]) + 0.05)
                        )
                        meld_cands.append(((t, t + 1, t + 2), w_seq))
            if not meld_cands:
                ok = False
                break
            mi = _weighted_pick_index([w for _, w in meld_cands], rng)
            if mi < 0:
                ok = False
                break
            mt3 = meld_cands[mi][0]
            for t in mt3:
                rem[t] -= 1
                chosen.append(t)
        if ok and len(chosen) == need:
            return chosen
    return None


def _sample_weighted_tiles(
    pool: list[int],
    need: int,
    weights: list[float],
    rng: random.Random,
) -> list[int]:
    """Sample `need` tiles from `pool` without replacement, proportional to `pool[t] * weights[t]`."""
    out: list[int] = []
    for _ in range(need):
        eff = [pool[t] * max(weights[t], 0.0) for t in range(27)]
        if sum(eff) <= 0.0:
            eff = [float(pool[t]) for t in range(27)]
        ti = _weighted_pick_index(eff, rng)
        if ti < 0:
            break
        pool[ti] -= 1
        out.append(ti)
    return out


def sample_determinized_worlds(
    state: GameState,
    recorder: PublicRecorder | None,
    viewer: int,
    beliefs: dict[str, np.ndarray],
    num_worlds: int,
    rng: random.Random,
) -> list[tuple[dict[int, list[int]], list[int]]]:
    """Sample `num_worlds` leak-free, capacity-exact `(opp_counts_by_seat, wall_indices)` worlds.

    Uses calibrated neural beliefs (`tile_loc_prob [27,4]`, `opp_tenpai_prob [3]`,
    `opp_pure_prob [3,3]`, `dealin_prob [27]`) + hard public Mahjong constraints.
    """
    base_pool, opp_need, rob_pin_seat = _public_unseen_pool(state, viewer)
    wall_len = len(state.wall)
    tile_loc = np.asarray(beliefs["tile_loc_prob"], dtype=np.float64)    # [27, 4] (wall, next, across, prev)
    opp_tp = np.asarray(beliefs["opp_tenpai_prob"], dtype=np.float64)    # [3]
    opp_pure = np.asarray(beliefs["opp_pure_prob"], dtype=np.float64)    # [3, 3]
    dealin_p = np.asarray(beliefs["dealin_prob"], dtype=np.float64)      # [27]

    void_idx = [SUITS.index(vs) if vs is not None else None for vs in state.void_suits]
    forbidden_by_seat: dict[int, set[int]] = {}
    for p in range(4):
        if p == viewer:
            continue
        forb: set[int] = set()
        if recorder is not None:
            for t_str in recorder.cannot_win_since_tedashi[p]:
                # Parse tile string cleanly via Suit/rank
                suit_ch = t_str[-1]
                rank = int(t_str[:-1])
                s_idx = 0 if suit_ch == "W" else (1 if suit_ch == "T" else 2)
                forb.add(s_idx * 9 + (rank - 1))
        forbidden_by_seat[p] = forb

    rob_pin_tile: int | None = (
        state.pending_rob_kong.tile.index
        if (state.pending_rob_kong is not None and rob_pin_seat >= 0)
        else None
    )

    active_opps = [p for p in range(4) if p != viewer and not state.won[p]]
    won_opps = [p for p in range(4) if p != viewer and state.won[p]]

    worlds: list[tuple[dict[int, list[int]], list[int]]] = []
    for _ in range(num_worlds):
        pool = list(base_pool)
        opp_counts: dict[int, list[int]] = {p: [0] * 27 for p in range(4) if p != viewer}
        rem_need = dict(opp_need)

        # Pin the publicly announced rob-kong tile inside kong_player's hand
        if rob_pin_seat >= 0 and rob_pin_tile is not None and rem_need[rob_pin_seat] > 0:
            if pool[rob_pin_tile] > 0:
                pool[rob_pin_tile] -= 1
                opp_counts[rob_pin_seat][rob_pin_tile] += 1
                rem_need[rob_pin_seat] -= 1

        # Process active opponents in shuffled order so no seat gets systematic pool priority
        order = list(active_opps)
        rng.shuffle(order)
        for p in order:
            need = rem_need[p]
            if need <= 0:
                continue
            rel = (p + 4 - viewer) % 4  # 1, 2, or 3
            rel_idx = rel - 1
            vs = void_idx[p]

            # Sample pure-suit intent if model sees strong flush probability
            pure_suit: int | None = None
            p_pure_row = opp_pure[rel_idx]
            best_s = int(np.argmax(p_pure_row))
            if best_s != vs and float(p_pure_row[best_s]) >= 0.30 and rng.random() < float(p_pure_row[best_s]):
                pure_suit = best_s

            # Sample structured tenpai hand when Bernoulli(opp_tenpai_prob) hits & legal size
            want_tenpai = (
                p != rob_pin_seat
                and need % 3 == 1
                and rng.random() < float(opp_tp[rel_idx])
            )
            chosen: list[int] | None = None
            if want_tenpai:
                chosen = _sample_tenpai_hand(
                    pool=pool,
                    need=need,
                    void_suit_idx=vs,
                    tile_w=tile_loc[:, rel],
                    dealin_w=dealin_p,
                    forbidden_waits=forbidden_by_seat[p],
                    pure_suit_idx=pure_suit,
                    rng=rng,
                )

            if chosen is not None:
                for ti in chosen:
                    pool[ti] -= 1
                    opp_counts[p][ti] += 1
            else:
                w_vec = [float(tile_loc[t, rel]) + 0.01 for t in range(27)]
                if vs is not None:
                    for r in range(9):
                        w_vec[vs * 9 + r] *= 0.08
                if pure_suit is not None:
                    for s in range(3):
                        if s != pure_suit:
                            for r in range(9):
                                w_vec[s * 9 + r] *= 0.05
                sampled = _sample_weighted_tiles(pool, need, w_vec, rng)
                for ti in sampled:
                    opp_counts[p][ti] += 1

        # Already-won opponents hold dead concealed tiles (strictly non-void when available)
        for p in won_opps:
            need = rem_need[p]
            if need <= 0:
                continue
            rel = (p + 4 - viewer) % 4
            vs = void_idx[p]
            w_vec = [float(tile_loc[t, rel]) + 0.05 for t in range(27)]
            if vs is not None:
                for r in range(9):
                    w_vec[vs * 9 + r] = 0.0
            sampled = _sample_weighted_tiles(pool, need, w_vec, rng)
            for ti in sampled:
                opp_counts[p][ti] += 1

        # Whatever remains in `pool` is the exact hidden wall; shuffle it!
        wall_indices: list[int] = []
        for t in range(27):
            if pool[t] > 0:
                wall_indices.extend([t] * pool[t])
        rng.shuffle(wall_indices)
        # Guard against edge mismatch (e.g. partial synthetic test states)
        if len(wall_indices) > wall_len:
            wall_indices = wall_indices[:wall_len]
        worlds.append((opp_counts, wall_indices))
    return worlds


def _instantiate_rollout_game(
    base_state: GameState,
    viewer: int,
    opp_counts: dict[int, list[int]],
    wall_indices: list[int],
) -> Game:
    """Fast, strictly leak-free clone of `Game` with determinized hidden hands & wall.

    Zero leakage: resets `scores = [0, 0, 0, 0]` (measures pure future incremental EV) and
    clears hidden opponent `passed_hu_lock`/`passed_fan`/`last_drawn`.
    """
    cfg = base_state.rule_config or active_rule_config()
    hands: list[Hand] = []
    for p in range(4):
        if p == viewer:
            counts = list(base_state.hands[viewer].counts)
        else:
            counts = list(opp_counts[p])
        hands.append(Hand(counts=counts, melds=list(base_state.hands[p].melds)))

    wall = [Tile.from_index(ti) for ti in wall_indices]
    last_drawn: list[Tile | None] = [None, None, None, None]
    last_drawn[viewer] = base_state.last_drawn[viewer]
    prk_copy: PendingRobKong | None = None
    if base_state.pending_rob_kong is not None:
        prk = base_state.pending_rob_kong
        recomputed_rob_winners: list[int] = []
        if viewer in prk.winners:
            recomputed_rob_winners.append(viewer)
            for p in range(viewer + 1, 4):
                if p != prk.kong_player and not base_state.won[p] and p not in prk.robbers:
                    if hands[p].count(prk.tile) < 4:
                        hands[p].counts[prk.tile.index] += 1
                        ok_w = can_win(hands[p], base_state.void_suits[p])
                        hands[p].counts[prk.tile.index] -= 1
                        if ok_w:
                            recomputed_rob_winners.append(p)
        prk_copy = PendingRobKong(
            kong_player=prk.kong_player,
            tile=prk.tile,
            winners=recomputed_rob_winners,
            robbers=list(prk.robbers),
            immediate=prk.immediate,
        )
        if prk.immediate and prk.kong_player != viewer:
            last_drawn[prk.kong_player] = prk.tile

    # Recompute opponent `pending_winners` from determinized hands (never leak real opp win eligibility!)
    # Win priority resolves in seat order 0..3 before PONG/KONG/PASS, so only seats > viewer can remain.
    recomputed_pending_winners: list[int] = []
    if base_state.pending_discard is not None and viewer in base_state.pending_winners:
        pd = base_state.pending_discard
        recomputed_pending_winners.append(viewer)
        for p in range(viewer + 1, 4):
            if (
                p != pd.discarder
                and not base_state.won[p]
                and p not in base_state.pending_passers
                and hands[p].count(pd.tile) < 4
            ):
                hands[p].counts[pd.tile.index] += 1
                ok_w = can_win(hands[p], base_state.void_suits[p])
                hands[p].counts[pd.tile.index] -= 1
                if ok_w:
                    recomputed_pending_winners.append(p)

    passed_lock = [False, False, False, False]
    passed_fan = [0, 0, 0, 0]
    passed_lock[viewer] = bool(base_state.passed_hu_lock[viewer])
    passed_fan[viewer] = int(base_state.passed_fan[viewer])

    gang_records = [
        GangRecord(
            gang_id=g.gang_id,
            gang_player=g.gang_player,
            gang_type=g.gang_type,
            payments=tuple(g.payments),
            transferred_to=tuple(g.transferred_to),
            transfer_count=g.transfer_count,
            refunded=g.refunded,
        )
        for g in base_state.gang_records
    ]

    sim_state = GameState(
        hands=hands,
        wall=wall,
        dealer=base_state.dealer,
        current_player=base_state.current_player,
        phase=base_state.phase,
        void_suits=list(base_state.void_suits),
        scores=[0, 0, 0, 0],
        won=list(base_state.won),
        win_order=list(base_state.win_order),
        win_records=list(base_state.win_records),
        last_drawn=last_drawn,
        rivers=[list(r) for r in base_state.rivers],
        swap_choices=list(base_state.swap_choices),
        swap_direction=base_state.swap_direction,
        dice=base_state.dice,
        pending_discard=base_state.pending_discard,
        pending_winners=recomputed_pending_winners,
        pending_passers=list(base_state.pending_passers),
        pending_rob_kong=prk_copy,
        passed_hu_lock=passed_lock,
        passed_fan=passed_fan,
        gang_records=gang_records,
        next_gang_id=base_state.next_gang_id,
        last_transferable_gang_id=base_state.last_transferable_gang_id,
        after_kong_discard_player=base_state.after_kong_discard_player,
        current_draw_after_kong=base_state.current_draw_after_kong,
        current_draw_last_wall=base_state.current_draw_last_wall,
        pending_discard_after_kong=base_state.pending_discard_after_kong,
        pending_discard_last_wall=base_state.pending_discard_last_wall,
        finished=base_state.finished,
        next_dealer=base_state.next_dealer,
        first_win_multi_discarder=base_state.first_win_multi_discarder,
        rule_config=cfg,
    )
    sim_game = Game(seed=0, dealer=base_state.dealer, config=cfg)
    sim_game.state = sim_state
    return sim_game


def _clone_recorder_for_sim(
    base_recorder: PublicRecorder | None,
    sim_game: Game,
) -> PublicRecorder:
    rec = PublicRecorder(sim_game)
    if base_recorder is None:
        return rec
    rec.discards = [list(d) for d in base_recorder.discards]
    rec.discard_tsumogiri = [list(d) for d in base_recorder.discard_tsumogiri]
    rec.passed_since_tedashi = [set(s) for s in base_recorder.passed_since_tedashi]
    rec.cannot_win_since_tedashi = [set(s) for s in base_recorder.cannot_win_since_tedashi]
    rec.wins = list(base_recorder.wins)
    rec.last_drawn = list(base_recorder.last_drawn)
    rec.draw_counts = list(base_recorder.draw_counts)
    rec.drew_since_meld = list(base_recorder.drew_since_meld)
    rec.added_kongs = set(base_recorder.added_kongs)
    rec.kong_income = dict(base_recorder.kong_income)
    rec.after_meld_turn = list(base_recorder.after_meld_turn)
    rec.discard_events = list(base_recorder.discard_events)
    rec.action_events = list(base_recorder.action_events)
    return rec


def _fast_rollout_action(state: GameState, actor: int, legal: Sequence[Action]) -> Action:
    """Ultra-fast (~0.02 ms) tactical rollout policy using exact `shanten` + safety + efficiency."""
    if len(legal) == 1:
        return legal[0]

    # 1. Always take immediate wins during rollout continuation
    for a in legal:
        if a.kind in (ActionKind.SELF_WIN, ActionKind.WIN, ActionKind.ROB_KONG_WIN):
            return a

    hand = state.hands[actor]
    vs = state.void_suits[actor]

    # 2. Response phase (PONG / EXPOSED KONG / PASS)
    if state.pending_discard is not None:
        cur_sh = shanten(hand, vs)
        kong_act = next((a for a in legal if a.kind is ActionKind.KONG), None)
        pong_act = next((a for a in legal if a.kind is ActionKind.PONG), None)
        pass_act = next((a for a in legal if a.kind is ActionKind.PASS), legal[0])
        if kong_act is not None and kong_act.tile is not None:
            if cur_sh <= 1 and len(state.wall) >= 4:
                return kong_act
        if pong_act is not None and pong_act.tile is not None:
            # Check if ponging reduces shanten (after optimal discard)
            ti = pong_act.tile.index
            hand.counts[ti] -= 2
            hand.melds.append(Meld(kind=MeldKind.PONG, tiles=(pong_act.tile,) * 3, exposed=True))
            best_after = 99
            for idx in range(27):
                if hand.counts[idx] > 0:
                    hand.counts[idx] -= 1
                    s = shanten(hand, vs)
                    hand.counts[idx] += 1
                    if s < best_after:
                        best_after = s
            hand.melds.pop()
            hand.counts[ti] += 2
            if best_after < cur_sh:
                return pong_act
        return pass_act

    # 3. Own turn: check concealed/added kong first
    for a in legal:
        if a.kind is ActionKind.KONG and a.tile is not None:
            if a.kong_kind is GangKind.CONCEALED:
                # Concealed kong is almost always +EV when not breaking tenpai
                cur_sh = shanten(hand, vs)
                ti = a.tile.index
                hand.counts[ti] -= 4
                hand.melds.append(Meld(kind=MeldKind.KONG, tiles=(a.tile,) * 4, exposed=False))
                new_sh = shanten(hand, vs)
                hand.melds.pop()
                hand.counts[ti] += 4
                if new_sh <= cur_sh:
                    return a
            elif a.kong_kind is GangKind.ADDED and len(state.wall) >= 6:
                cur_sh = shanten(hand, vs)
                ti = a.tile.index
                hand.counts[ti] -= 1
                new_sh = shanten(hand, vs)
                hand.counts[ti] += 1
                if new_sh <= cur_sh:
                    return a

    # 4. Discard: minimize shanten, break ties by live acceptance & public river safety
    discards = [a for a in legal if a.kind is ActionKind.DISCARD and a.tile is not None]
    if not discards:
        return legal[0]
    if len(discards) == 1:
        return discards[0]

    # Visible count for fast acceptance + safety tie-breaking
    vis = list(hand.counts)
    river_safe = [0] * 27
    opp_flush_suits = [0, 0, 0]
    for p in range(4):
        for m in state.hands[p].melds:
            for mt in m.tiles:
                vis[mt.index] += 1
        for rt in state.rivers[p]:
            ti = rt.index
            vis[ti] += 1
            if p != actor and not state.won[p]:
                river_safe[ti] += 1
        if p != actor and not state.won[p] and len(state.hands[p].melds) >= 2:
            msuits = {m.tiles[0].index // 9 for m in state.hands[p].melds}
            if len(msuits) == 1:
                opp_flush_suits[next(iter(msuits))] += 1

    best_act = discards[0]
    best_key = (-99, -999.0)
    is_late = len(state.wall) <= 18
    for a in discards:
        ti = a.tile.index
        hand.counts[ti] -= 1
        s = shanten(hand, vs)
        # Fast acceptance estimate on tenpai / 1-shanten
        acc = 0.0
        if s <= 1:
            u = useful_tiles(hand, vs)
            acc = float(sum(max(0, 4 - vis[_STR_TO_IDX[ut]]) for ut in u))
        hand.counts[ti] += 1

        suit_i = ti // 9
        rank = (ti % 9) + 1
        safety = 0.0
        if river_safe[ti] > 0:
            safety += 1.2 * river_safe[ti]
        if opp_flush_suits[suit_i] > 0:
            safety -= (4.0 if is_late else 1.8) * opp_flush_suits[suit_i]
        if rank in (1, 9):
            safety += 0.35
        elif 4 <= rank <= 6 and is_late:
            safety -= 0.45

        key = (-s, acc * (1.2 if s == 0 else 0.7) + safety)
        if key > best_key:
            best_key = key
            best_act = a
    return best_act


class BeliefRolloutPolicy:
    """System 2 Belief-Guided Rollout Search wrapper around any `TileSeqPolicy` (`v7` or `v8`)."""

    uses_rust_v7 = False

    def __init__(
        self,
        checkpoint_path: Path | str,
        *,
        device: str = "cpu",
        config: SearchConfig | None = None,
    ) -> None:
        self.base_policy = TileSeqPolicy(checkpoint_path, device=device, stochastic=False)
        self.model = self.base_policy.model
        self.device = self.base_policy.device
        self.is_v8 = self.base_policy.is_v8
        self.is_v9 = self.base_policy.is_v9
        self.meta = self.base_policy.meta
        self.config = config or SearchConfig()
        self._call_counter = 0

        # Cumulative runtime telemetry
        self.stats_total_decisions = 0
        self.stats_searched = 0
        self.stats_overrides = 0

    @torch.no_grad()
    def _infer_policy_and_beliefs(
        self,
        state: GameState,
        recorder: PublicRecorder | None,
        actor: int,
        legal_actions: Sequence[Action],
    ) -> tuple[np.ndarray, float, dict[str, np.ndarray]]:
        tile_np, glob_np, seq_t_np, seq_m_np, mask_np, opp_np = self.base_policy.encode_from_game(
            state, recorder, actor, legal_actions
        )
        tile_t = torch.from_numpy(tile_np).unsqueeze(0).to(self.device)
        glob_t = torch.from_numpy(glob_np).unsqueeze(0).to(self.device)
        seq_tt = torch.from_numpy(seq_t_np).unsqueeze(0).to(self.device)
        seq_mt = torch.from_numpy(seq_m_np).unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(self.device)
        opp_t = torch.from_numpy(opp_np).unsqueeze(0).to(self.device) if opp_np is not None else None

        if getattr(self.model.config, "enable_aux_heads", False):
            out = self.model.forward_with_aux(
                tile_t, glob_t, seq_tt, seq_mt, legal_mask=mask_t, opp_obs=opp_t
            )
            probs = torch.softmax(out.policy_logits[0], dim=-1).cpu().numpy()
            val = float(out.value[0].item())
            beliefs = {
                "dealin_prob": torch.sigmoid(out.dealin_logits[0]).cpu().numpy(),
                "tile_loc_prob": torch.softmax(out.tile_loc_logits[0], dim=-1).cpu().numpy(),
                "opp_tenpai_prob": torch.sigmoid(out.opp_tenpai_logits[0]).cpu().numpy(),
                "opp_pure_prob": torch.sigmoid(out.opp_pure_logits[0]).cpu().numpy(),
            }
        else:
            out = self.model(tile_t, glob_t, seq_tt, seq_mt, legal_mask=mask_t, opp_obs=opp_t)
            probs = torch.softmax(out.policy_logits[0], dim=-1).cpu().numpy()
            val = float(out.value[0].item())
            beliefs = {
                "dealin_prob": np.full((27,), 0.05, dtype=np.float32),
                "tile_loc_prob": np.full((27, 4), 0.25, dtype=np.float32),
                "opp_tenpai_prob": np.full((3,), 0.25, dtype=np.float32),
                "opp_pure_prob": np.zeros((3, 3), dtype=np.float32),
            }
        return probs, val, beliefs

    @torch.no_grad()
    def _batch_policy_actions(
        self,
        items: list[tuple[GameState, PublicRecorder | None, int, list[Action]]],
    ) -> list[Action]:
        """Run one batched forward pass of the base neural model for multiple rollout branches."""
        if not items:
            return []
        t_list, g_list, st_list, sm_list, m_list, o_list = [], [], [], [], [], []
        for st, rec, act_seat, leg in items:
            t_np, g_np, st_np, sm_np, m_np, o_np = self.base_policy.encode_from_game(st, rec, act_seat, leg)
            t_list.append(t_np)
            g_list.append(g_np)
            st_list.append(st_np)
            sm_list.append(sm_np)
            m_list.append(m_np)
            if o_np is not None:
                o_list.append(o_np)
        tile_t = torch.from_numpy(np.stack(t_list, axis=0)).to(self.device)
        glob_t = torch.from_numpy(np.stack(g_list, axis=0)).to(self.device)
        seq_tt = torch.from_numpy(np.stack(st_list, axis=0)).to(self.device)
        seq_mt = torch.from_numpy(np.stack(sm_list, axis=0)).to(self.device)
        mask_t = torch.from_numpy(np.stack(m_list, axis=0)).to(self.device)
        opp_t = torch.from_numpy(np.stack(o_list, axis=0)).to(self.device) if o_list else None
        out = self.model(tile_t, glob_t, seq_tt, seq_mt, legal_mask=mask_t, opp_obs=opp_t)
        picked = out.policy_logits.argmax(dim=-1).cpu().tolist()
        chosen_acts: list[Action] = []
        for (_st, _rec, _seat, leg), idx in zip(items, picked):
            found = leg[0]
            for a in leg:
                if engine_action_to_index(a) == idx:
                    found = a
                    break
            chosen_acts.append(found)
        return chosen_acts

    @torch.no_grad()
    def _batch_value(
        self,
        states_and_recs: list[tuple[GameState, PublicRecorder | None]],
        viewer: int,
    ) -> np.ndarray:
        if not states_and_recs:
            return np.zeros((0,), dtype=np.float32)
        t_list, g_list, st_list, sm_list, o_list = [], [], [], [], []
        for st, rec in states_and_recs:
            t_np, g_np, st_np, sm_np, _m_np, o_np = self.base_policy.encode_from_game(st, rec, viewer, [])
            t_list.append(t_np)
            g_list.append(g_np)
            st_list.append(st_np)
            sm_list.append(sm_np)
            if o_np is not None:
                o_list.append(o_np)
        tile_t = torch.from_numpy(np.stack(t_list, axis=0)).to(self.device)
        glob_t = torch.from_numpy(np.stack(g_list, axis=0)).to(self.device)
        seq_tt = torch.from_numpy(np.stack(st_list, axis=0)).to(self.device)
        seq_mt = torch.from_numpy(np.stack(sm_list, axis=0)).to(self.device)
        opp_t = torch.from_numpy(np.stack(o_list, axis=0)).to(self.device) if o_list else None
        out = self.model(tile_t, glob_t, seq_tt, seq_mt, legal_mask=None, opp_obs=opp_t)
        return out.value.float().cpu().numpy()

    def _select_candidates(
        self,
        state: GameState,
        legal_actions: Sequence[Action],
        probs: np.ndarray,
        beliefs: dict[str, np.ndarray],
    ) -> tuple[list[tuple[Action, float]], str | None]:
        """Decide whether to trigger System 2 search and return `(candidates, trigger_reason)`."""
        cfg = self.config
        by_idx: dict[int, Action] = {}
        for act in legal_actions:
            idx = engine_action_to_index(act)
            if idx not in by_idx:
                by_idx[idx] = act

        ranked = sorted(
            ((act, float(probs[idx])) for idx, act in by_idx.items()),
            key=lambda kv: kv[1],
            reverse=True,
        )
        if len(ranked) <= 1 or state.phase != "play":
            return ranked[:1], None

        top1_act, top1_p = ranked[0]
        has_win_choice = any(
            a.kind in (ActionKind.WIN, ActionKind.SELF_WIN, ActionKind.ROB_KONG_WIN) for a, _ in ranked
        )
        has_claim_choice = any(a.kind in (ActionKind.PONG, ActionKind.KONG) for a, _ in ranked)

        trigger_reason: str | None = None
        if has_win_choice and (
            cfg.always_search_win_choice
            or (top1_p < cfg.trigger_win_prob and len(state.wall) <= cfg.max_win_search_wall)
        ):
            trigger_reason = "win_vs_greed"
        elif has_claim_choice and top1_p < cfg.trigger_claim_prob:
            trigger_reason = "claim_decision"
        elif len(state.wall) <= cfg.max_uncertain_wall and top1_p < cfg.trigger_top1_prob:
            trigger_reason = "uncertain_play"
        elif len(state.wall) <= cfg.trigger_endgame_wall and top1_p < cfg.trigger_endgame_top1_prob:
            dealin_p = beliefs["dealin_prob"]
            max_risk = max(
                (float(dealin_p[a.tile.index]) for a, _ in ranked[: cfg.max_candidates] if a.tile is not None),
                default=0.0,
            )
            if max_risk >= cfg.trigger_endgame_dealin:
                trigger_reason = "endgame_dealin"

        if trigger_reason is None:
            return ranked[:1], None

        cands: list[tuple[Action, float]] = [ranked[0]]
        for act, p in ranked[1:]:
            if len(cands) >= cfg.max_candidates:
                break
            if p >= cfg.min_cand_prob:
                cands.append((act, p))
        if len(cands) <= 1:
            return ranked[:1], None
        return cands, trigger_reason

    def choose_with_diagnostics(
        self,
        state: GameState,
        recorder: PublicRecorder | None,
        actor: int,
        legal_actions: Sequence[Action],
    ) -> tuple[Action, dict[str, Any]]:
        self.stats_total_decisions += 1
        if len(legal_actions) == 1:
            return legal_actions[0], {"searched": False, "reason": "forced"}

        probs, root_val, beliefs = self._infer_policy_and_beliefs(state, recorder, actor, legal_actions)
        cands, reason = self._select_candidates(state, legal_actions, probs, beliefs)
        if reason is None or len(cands) <= 1:
            return cands[0][0], {
                "searched": False,
                "reason": None,
                "top1_prob": cands[0][1],
                "root_val_pts": round(root_val * 10.0, 2),
            }

        self.stats_searched += 1
        self._call_counter += 1
        cfg = self.config
        rng = random.Random(cfg.seed * 1000003 + self._call_counter * 97 + actor * 13 + len(state.wall) * 7)

        worlds = sample_determinized_worlds(
            state=state,
            recorder=recorder,
            viewer=actor,
            beliefs=beliefs,
            num_worlds=cfg.num_worlds,
            rng=rng,
        )

        use_neural = cfg.rollout_mode == "neural"
        use_hybrid = (cfg.rollout_mode == "hybrid") and (len(state.wall) > cfg.endgame_full_wall)
        need_rec = use_neural or use_hybrid
        ply_limit = (
            (
                80
                if reason == "win_vs_greed"
                else (cfg.max_plies * 2 if len(state.wall) <= cfg.endgame_full_wall else cfg.max_plies)
            )
            if use_neural
            else (cfg.max_plies if use_hybrid else 200)
        )

        m_cnt = len(cands)
        k_cnt = len(worlds)
        rewards = np.zeros((m_cnt, k_cnt), dtype=np.float64)

        leaf_items: list[tuple[int, int, GameState, PublicRecorder | None, float]] = []

        if use_neural:
            # Lockstep batched pure-neural rollout: ALL 4 seats played by the neural model itself!
            active_branches: list[tuple[int, int, Game, PublicRecorder]] = []
            for k, (opp_counts, wall_indices) in enumerate(worlds):
                for m_idx, (cand_act, _cand_p) in enumerate(cands):
                    sim_game = _instantiate_rollout_game(state, actor, opp_counts, wall_indices)
                    sim_rec = _clone_recorder_for_sim(recorder, sim_game)
                    try:
                        sim_rec.step(actor, cand_act)
                    except Exception:
                        rewards[m_idx, k] = -10.0
                        continue
                    st = sim_game.state
                    if st.finished or st.won[actor]:
                        rewards[m_idx, k] = float(st.scores[actor])
                    else:
                        active_branches.append((m_idx, k, sim_game, sim_rec))

            plies = 0
            while active_branches and plies < ply_limit:
                # Auto-advance forced single-action steps (0 NN cost) before batching non-trivial turns
                nn_batch_indices: list[int] = []
                nn_batch_inputs: list[tuple[GameState, PublicRecorder | None, int, list[Action]]] = []
                next_active: list[tuple[int, int, Game, PublicRecorder]] = []

                for m_idx, k, sim_game, sim_rec in active_branches:
                    st = sim_game.state
                    while not st.finished and not st.won[actor]:
                        nxt = next_actor(sim_game)
                        if nxt is None:
                            break
                        leg = sim_game.legal_actions(nxt)
                        if not leg:
                            break
                        if len(leg) == 1:
                            sim_rec.step(nxt, leg[0])
                        else:
                            nn_batch_indices.append(len(next_active))
                            nn_batch_inputs.append((st, sim_rec, nxt, leg))
                            next_active.append((m_idx, k, sim_game, sim_rec))
                            break
                    else:
                        rewards[m_idx, k] = float(st.scores[actor])

                if not nn_batch_inputs:
                    active_branches = []
                    break

                acts = self._batch_policy_actions(nn_batch_inputs)
                still_active: list[tuple[int, int, Game, PublicRecorder]] = []
                for bi, act_sim in zip(nn_batch_indices, acts):
                    m_idx, k, sim_game, sim_rec = next_active[bi]
                    nxt = next_actor(sim_game)
                    if nxt is not None:
                        sim_rec.step(nxt, act_sim)
                    st = sim_game.state
                    if st.finished or st.won[actor]:
                        rewards[m_idx, k] = float(st.scores[actor])
                    else:
                        still_active.append((m_idx, k, sim_game, sim_rec))
                active_branches = still_active
                plies += 1

            for m_idx, k, sim_game, sim_rec in active_branches:
                st = sim_game.state
                if st.finished or st.won[actor]:
                    rewards[m_idx, k] = float(st.scores[actor])
                else:
                    pub_kong_leaf = _public_kong_balance(st, actor)
                    offset = float(st.scores[actor] - pub_kong_leaf)
                    leaf_items.append((m_idx, k, st, sim_rec, offset))
        else:
            for k, (opp_counts, wall_indices) in enumerate(worlds):
                for m_idx, (cand_act, _cand_p) in enumerate(cands):
                    sim_game = _instantiate_rollout_game(state, actor, opp_counts, wall_indices)
                    sim_rec = _clone_recorder_for_sim(recorder, sim_game) if need_rec else None
                    try:
                        if sim_rec is not None:
                            sim_rec.step(actor, cand_act)
                        else:
                            sim_game.step(actor, cand_act)
                    except Exception:
                        rewards[m_idx, k] = -10.0
                        continue

                    plies = 0
                    st = sim_game.state
                    while not st.finished and not st.won[actor] and plies < ply_limit:
                        nxt = next_actor(sim_game)
                        if nxt is None:
                            break
                        leg = sim_game.legal_actions(nxt)
                        if not leg:
                            break
                        act_sim = _fast_rollout_action(st, nxt, leg)
                        if sim_rec is not None:
                            sim_rec.step(nxt, act_sim)
                        else:
                            sim_game.step(nxt, act_sim)
                        plies += 1

                    if st.finished or st.won[actor] or not use_hybrid:
                        rewards[m_idx, k] = float(st.scores[actor])
                    else:
                        pub_kong_leaf = _public_kong_balance(st, actor)
                        offset = float(st.scores[actor] - pub_kong_leaf)
                        leaf_items.append((m_idx, k, st, sim_rec, offset))

        if leaf_items:
            leaf_vals = self._batch_value([(it[2], it[3]) for it in leaf_items], viewer=actor)
            for (m_idx, k, _st, _rec, offset), v_norm in zip(leaf_items, leaf_vals):
                rewards[m_idx, k] = offset + float(v_norm) * 10.0

        # Paired CRN evaluation relative to neural top-1 (m_idx == 0)
        p0 = max(cands[0][1], 1e-6)
        base_r = rewards[0]
        cand_summaries: list[dict[str, Any]] = []
        best_idx = 0
        best_lcb = 0.0

        for m_idx, (act, p_m) in enumerate(cands):
            mean_ev = float(np.mean(rewards[m_idx]))
            if m_idx == 0:
                delta = 0.0
                se = 0.0
                lcb = 0.0
            else:
                diffs = rewards[m_idx] - base_r
                delta = float(np.mean(diffs))
                se = float(np.std(diffs, ddof=1) / math.sqrt(k_cnt)) if k_cnt > 1 else 0.0
                prior_reg = cfg.prior_weight * math.log(max(p_m, 1e-6) / p0)
                lcb = delta - cfg.z_guard * se + prior_reg
                if lcb > best_lcb and lcb > cfg.min_lcb_gain:
                    best_lcb = lcb
                    best_idx = m_idx
            cand_summaries.append(
                {
                    "kind": act.kind.value,
                    "tile": None if act.tile is None else tile_to_str(act.tile),
                    "prior": round(p_m, 4),
                    "ev": round(mean_ev, 3),
                    "delta_vs_top1": round(delta, 3),
                    "se": round(se, 3),
                    "lcb": round(lcb, 3),
                }
            )

        overrode = best_idx != 0
        if overrode:
            self.stats_overrides += 1
        return cands[best_idx][0], {
            "searched": True,
            "reason": reason,
            "mode": cfg.rollout_mode,
            "worlds": k_cnt,
            "overrode": overrode,
            "candidates": cand_summaries,
        }

    def choose_from_game(
        self,
        engine_state: GameState,
        recorder: PublicRecorder | None,
        actor: int,
        legal_actions: Sequence[Action],
    ) -> Action:
        act, _ = self.choose_with_diagnostics(engine_state, recorder, actor, legal_actions)
        return act
