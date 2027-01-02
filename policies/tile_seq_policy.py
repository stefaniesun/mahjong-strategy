"""Arena & inference policy wrapper for `TileSeqNet` + native Rust `encoder.v7`.

Guarantees 100% zero feature skew between training (`RustGame.encode_v7`) and
evaluation (`TileSeqPolicy.choose_from_rust`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from engine.actions import Action, ActionKind
from engine.config import active_rule_config
from engine.gang import GangKind
from engine.meld import MeldKind
from engine.tiles import SUITS, tile_to_str
from engine.win_check import can_win
from learning.models.tile_seq_net import (
    V7_ACTION_SIZE,
    V7_GLOBAL_DIM,
    V7_NUM_TILES,
    V7_PAD_TILE,
    V7_SEQ_LEN,
    V7_SEQ_META_DIM,
    V7_TILE_DIM,
    V8_GLOBAL_DIM,
    V8_PAD_TILE,
    V8_SEQ_LEN,
    V8_SEQ_META_DIM,
    V8_TILE_DIM,
    V9_GLOBAL_DIM,
    V9_OPP_DIM,
    V9_PAD_TILE,
    V9_SEQ_LEN,
    V9_SEQ_META_DIM,
    V9_TILE_DIM,
    TileSeqNet,
    TileSeqNetConfig,
)
from state.action_space import action_to_index


def engine_action_to_index(action: Action) -> int:
    """Convert Python `engine.actions.Action` to exact 637-action index.

    Uses `tile_to_str(tile)` (e.g. '5W') rather than `str(tile)` to match
    `state.action_space` and `mahjong_rust`.
    """
    kind = action.kind.value
    if kind in {"discard", "pong"}:
        if action.tile is None:
            raise ValueError(f"Action {action} missing tile")
        return action_to_index({"kind": kind, "tile": tile_to_str(action.tile)})
    if kind == "kong":
        if action.tile is None or action.kong_kind is None:
            raise ValueError(f"Kong action {action} missing tile or kong_kind")
        return action_to_index(
            {"kind": "kong", "tile": tile_to_str(action.tile), "kong_kind": action.kong_kind.value}
        )
    if kind == "declare_void":
        if action.suit is None:
            raise ValueError(f"DeclareVoid action {action} missing suit")
        return action_to_index({"kind": "declare_void", "suit": action.suit.value})
    if kind == "swap_three":
        tiles = tuple(sorted(action.tiles, key=lambda t: t.index))
        return action_to_index({"kind": "swap_three", "tiles": [tile_to_str(t) for t in tiles]})
    return action_to_index({"kind": kind})


def load_tile_seq_model(
    checkpoint_path: Path | str,
    device: str | torch.device = "cpu",
) -> tuple[TileSeqNet, dict]:
    """Load a `TileSeqNet` checkpoint (`architecture == 'tile_seq_v7'`)."""
    ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    arch = ckpt.get("architecture", "tile_seq_v7")
    if arch != "tile_seq_v7":
        raise ValueError(f"Expected architecture='tile_seq_v7', got {arch!r}")
    cfg_dict = ckpt.get("model_config") or {}
    cfg = TileSeqNetConfig(**cfg_dict)
    model = TileSeqNet(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def _action_human_label(action: Action, last_drawn=None) -> str:
    """将引擎 Action 格式化为前端可读的中文动作标签。"""
    from assistant.tiles import label as tile_label, suit_label

    kind = action.kind
    if kind is ActionKind.DISCARD and action.tile is not None:
        return f"打 {tile_label(tile_to_str(action.tile))}"
    if kind is ActionKind.PONG and action.tile is not None:
        return f"碰 {tile_label(tile_to_str(action.tile))}"
    if kind is ActionKind.KONG and action.tile is not None:
        kname = {
            GangKind.CONCEALED: "暗杠",
            GangKind.EXPOSED: "直明杠",
            GangKind.ADDED: "明杠" if action.tile == last_drawn else "补杠",
        }.get(action.kong_kind, "杠")
        return f"{kname} {tile_label(tile_to_str(action.tile))}"
    if kind is ActionKind.WIN:
        return "胡"
    if kind is ActionKind.SELF_WIN:
        return "自摸"
    if kind is ActionKind.ROB_KONG_WIN:
        return "抢杠胡"
    if kind is ActionKind.PASS:
        return "过"
    if kind is ActionKind.DECLARE_VOID and action.suit is not None:
        return f"定缺 {suit_label(action.suit.value)}"
    if kind is ActionKind.SWAP_THREE and action.tiles:
        ordered = sorted(action.tiles, key=lambda t: t.index)
        return "换出 " + "·".join(tile_label(tile_to_str(t)) for t in ordered)
    return kind.value


def encode_v7_from_game(
    state,
    recorder,
    viewer: int,
    legal_actions: Sequence[Action],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-Python 1:1 mirror of `rust_engine/src/encoder_v7.rs` for zero-Rust local inference.

    100% leak-free: never reads hidden hands of other players.
    Returns `(tile_obs [27,42], global_obs [48], seq_tiles [72], seq_meta [72,7], legal_mask [637])`.
    """
    tile_obs = np.zeros((V7_NUM_TILES, V7_TILE_DIM), dtype=np.float32)
    global_obs = np.zeros((V7_GLOBAL_DIM,), dtype=np.float32)
    seq_tiles = np.full((V7_SEQ_LEN,), V7_PAD_TILE, dtype=np.int64)
    seq_meta = np.zeros((V7_SEQ_LEN, V7_SEQ_META_DIM), dtype=np.float32)
    legal_mask = np.zeros((V7_ACTION_SIZE,), dtype=np.bool_)

    for act in legal_actions:
        idx = engine_action_to_index(act)
        legal_mask[idx] = True

    def rel_seat(seat: int) -> int:
        return (seat + 4 - viewer) % 4

    # 1. Public visible counts (viewer hand + all melds + all rivers + other winners' win tiles)
    visible = [0] * V7_NUM_TILES
    viewer_counts = state.hands[viewer].counts
    for t in range(V7_NUM_TILES):
        visible[t] += int(viewer_counts[t])

    meld_val = [[0.0] * V7_NUM_TILES for _ in range(4)]
    river_cnt = [[0] * V7_NUM_TILES for _ in range(4)]
    for p in range(4):
        rs = rel_seat(p)
        for m in state.hands[p].melds:
            ti = m.tiles[0].index
            if m.kind is MeldKind.PONG:
                cnt, val = 3, 0.75
            elif m.kind is MeldKind.KONG:
                cnt, val = 4, 1.0
            else:
                cnt, val = 1, 0.5
            visible[ti] += cnt
            if val > meld_val[rs][ti]:
                meld_val[rs][ti] = val
        for rt in state.rivers[p]:
            ti = rt.index
            visible[ti] += 1
            river_cnt[rs][ti] += 1

    win_tile_flag = [0.0] * V7_NUM_TILES
    for p in range(4):
        wr = state.win_records[p]
        if wr is not None and wr.tile is not None:
            wt = wr.tile.index
            win_tile_flag[wt] = 1.0
            if p != viewer:
                visible[wt] = min(4, visible[wt] + 1)

    discard_evs = getattr(recorder, "discard_events", None) or []
    tedashi_flag = [[0.0] * V7_NUM_TILES for _ in range(4)]
    for ev_seat, ev_tile, ev_tsumo, _ev_am, _ev_turn in discard_evs:
        if not ev_tsumo:
            tedashi_flag[rel_seat(ev_seat)][ev_tile] = 1.0

    pending_tile: int | None = None
    if state.pending_rob_kong is not None:
        pending_tile = state.pending_rob_kong.tile.index
    elif state.pending_discard is not None:
        pending_tile = state.pending_discard.tile.index

    swap_given_flag = [0.0] * V7_NUM_TILES
    if state.swap_choices[viewer] is not None:
        for t in state.swap_choices[viewer]:
            swap_given_flag[t.index] = 1.0

    swap_recv_flag = [0.0] * V7_NUM_TILES
    if state.phase != "swap_three" and all(c is not None for c in state.swap_choices):
        giver = (viewer + state.swap_direction) % 4
        if state.swap_choices[giver] is not None:
            for t in state.swap_choices[giver]:
                swap_recv_flag[t.index] = 1.0

    last_drawn_tile = state.last_drawn[viewer].index if state.last_drawn[viewer] is not None else None
    void_idx = [SUITS.index(vs) if vs is not None else None for vs in state.void_suits]

    # 2. Fill tile_obs [27, 42]
    for t in range(V7_NUM_TILES):
        row = tile_obs[t]
        sc = int(viewer_counts[t])
        row[0] = 1.0 if sc >= 1 else 0.0
        row[1] = 1.0 if sc >= 2 else 0.0
        row[2] = 1.0 if sc >= 3 else 0.0
        row[3] = 1.0 if sc >= 4 else 0.0
        row[4] = sc * 0.25

        vc = min(4, visible[t])
        row[5] = 1.0 if vc >= 1 else 0.0
        row[6] = 1.0 if vc >= 2 else 0.0
        row[7] = 1.0 if vc >= 3 else 0.0
        row[8] = 1.0 if vc >= 4 else 0.0
        row[9] = (4 - vc) * 0.25

        suit = t // 9
        rank = (t % 9) + 1
        for rs in range(4):
            abs_p = (viewer + rs) % 4
            row[10 + rs] = meld_val[rs][t]
            row[14 + rs] = river_cnt[rs][t] * 0.25
            row[18 + rs] = tedashi_flag[rs][t]
            is_void = void_idx[abs_p] == suit
            row[22 + rs] = 1.0 if (river_cnt[rs][t] > 0 or is_void) else 0.0
            row[26 + rs] = 1.0 if is_void else 0.0

        row[30] = 1.0 if pending_tile == t else 0.0
        row[31] = 1.0 if last_drawn_tile == t else 0.0
        row[32] = swap_given_flag[t]
        row[33] = swap_recv_flag[t]
        row[34] = win_tile_flag[t]

        row[35 + suit] = 1.0
        row[38] = rank / 9.0
        row[39] = 1.0 if (rank == 1 or rank == 9) else 0.0
        row[40] = 1.0 if (3 <= rank <= 7) else 0.0
        row[41] = 1.0 if legal_mask[t] else 0.0

    # 3. Fill global_obs [48]
    if state.phase == "swap_three":
        global_obs[0] = 1.0
    elif state.phase == "declare_void":
        global_obs[1] = 1.0
    elif state.phase == "play":
        if state.pending_rob_kong is not None:
            global_obs[4] = 1.0
        elif state.pending_discard is not None:
            global_obs[3] = 1.0
        else:
            global_obs[2] = 1.0

    wc = len(state.wall)
    global_obs[5] = wc / 108.0
    global_obs[6] = 1.0 if wc <= 12 else 0.0
    global_obs[7] = 1.0 if wc <= 4 else 0.0

    if state.swap_direction == 1:
        global_obs[8] = 1.0
    elif state.swap_direction == 2:
        global_obs[9] = 1.0
    elif state.swap_direction == -1:
        global_obs[10] = 1.0

    # Public kong-only cash balance (strictly masks mid-hand win payouts so
    # the model cannot infer hidden winners' fan counts before hand settlement).
    pub_kong_scores = [0, 0, 0, 0]
    for gr in getattr(state, "gang_records", ()) or ():
        if getattr(gr, "refunded", False):
            continue
        tot = 0
        for payer, amt in gr.payments:
            pub_kong_scores[payer] -= int(amt)
            pub_kong_scores[gr.gang_player] += int(amt)
            tot += int(amt)
        for winner in gr.transferred_to:
            pub_kong_scores[gr.gang_player] -= tot
            pub_kong_scores[winner] += tot

    for rs in range(4):
        abs_p = (viewer + rs) % 4
        global_obs[11 + rs] = 1.0 if abs_p == state.dealer else 0.0
        global_obs[15 + rs] = 1.0 if state.won[abs_p] else 0.0
        global_obs[19 + rs] = state.hands[abs_p].size / 14.0
        global_obs[23 + rs] = len(state.hands[abs_p].melds) * 0.25
        global_obs[27 + rs] = min(len(state.rivers[abs_p]) / 20.0, 1.5)
        global_obs[31 + rs] = max(-2.0, min(2.0, pub_kong_scores[abs_p] / 20.0))

    global_obs[35] = 1.0 if state.passed_hu_lock[viewer] else 0.0
    global_obs[36] = state.passed_fan[viewer] * 0.25
    global_obs[37] = 1.0 if state.current_draw_after_kong else 0.0
    global_obs[38] = 1.0 if state.current_draw_last_wall else 0.0
    global_obs[39] = 1.0 if state.pending_discard_after_kong else 0.0
    global_obs[40] = 1.0 if state.pending_discard_last_wall else 0.0

    if state.pending_discard is not None:
        global_obs[41 + rel_seat(state.pending_discard.discarder)] = 1.0
    elif state.pending_rob_kong is not None:
        global_obs[41 + rel_seat(state.pending_rob_kong.kong_player)] = 1.0

    global_obs[45] = len(state.win_order) / 3.0
    vs_idx = void_idx[viewer]
    if vs_idx is not None:
        base = vs_idx * 9
        global_obs[46] = sum(int(viewer_counts[i]) for i in range(base, base + 9)) / 14.0
    global_obs[47] = 1.0 if can_win(state.hands[viewer], state.void_suits[viewer]) else 0.0

    # 4. Fill chronological discard timeline (most recent <= 72 discards)
    recent = discard_evs[-V7_SEQ_LEN:]
    for i, (ev_seat, ev_tile, ev_tsumo, ev_am, ev_turn) in enumerate(recent):
        seq_tiles[i] = ev_tile
        rs = rel_seat(ev_seat)
        seq_meta[i, rs] = 1.0
        seq_meta[i, 4] = 1.0 if ev_tsumo else 0.0
        seq_meta[i, 5] = 1.0 if ev_am else 0.0
        seq_meta[i, 6] = min(ev_turn / 72.0, 1.5)

    return tile_obs, global_obs, seq_tiles, seq_meta, legal_mask


def encode_v8_from_game(
    state,
    recorder,
    viewer: int,
    legal_actions: Sequence[Action],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-Python 1:1 mirror of `rust_engine/src/encoder_v8.rs`.

    100% leak-free: masks mid-hand win payouts, appends 8 room-rule features to `global_obs [56]`,
    and encodes full public action timeline (`discard`, `pong`, `kong_*`, `win_*`) into
    `seq_tiles [128]` + `seq_meta [128, 14]`.
    """
    tile_obs, glob48, _st7, _sm7, legal_mask = encode_v7_from_game(state, recorder, viewer, legal_actions)
    global_obs = np.zeros((V8_GLOBAL_DIM,), dtype=np.float32)
    global_obs[:V7_GLOBAL_DIM] = glob48

    cfg = getattr(state, "rule_config", None) or active_rule_config()
    max_fan = int(cfg.max_fan)
    global_obs[48] = min(2.0, max(0.0, max_fan / 6.0))
    global_obs[49] = 1.0 if max_fan == 3 else 0.0
    global_obs[50] = 1.0 if max_fan == 4 else 0.0
    global_obs[51] = 1.0 if max_fan >= 5 else 0.0
    global_obs[52] = 1.0 if str(cfg.self_draw_mode) == "add_fan" else 0.0
    global_obs[53] = min(2.0, max(0.0, float(cfg.ming_gang_each) * 0.5))
    global_obs[54] = min(2.0, max(0.0, float(cfg.buji_gang_each) * 0.5))
    global_obs[55] = min(2.0, max(0.0, float(cfg.base_score) / 10.0))

    seq_tiles = np.full((V8_SEQ_LEN,), V8_PAD_TILE, dtype=np.int64)
    seq_meta = np.zeros((V8_SEQ_LEN, V8_SEQ_META_DIM), dtype=np.float32)
    act_evs = getattr(recorder, "action_events", None) or []
    recent = act_evs[-V8_SEQ_LEN:]
    for i, (ev_seat, ev_tile, ev_kind, ev_tsumo, ev_am, ev_seq) in enumerate(recent):
        seq_tiles[i] = int(ev_tile)
        rs = (int(ev_seat) + 4 - viewer) % 4
        seq_meta[i, rs] = 1.0
        seq_meta[i, 4 + min(6, max(0, int(ev_kind)))] = 1.0
        seq_meta[i, 11] = 1.0 if ev_tsumo else 0.0
        seq_meta[i, 12] = 1.0 if ev_am else 0.0
        seq_meta[i, 13] = min(float(ev_seq) / 128.0, 1.5)

    return tile_obs, global_obs, seq_tiles, seq_meta, legal_mask


def _analyze_v9_public_timeline(state, recorder, viewer: int) -> dict:
    """Pure-public chronological pass mirroring `rust_engine/src/encoder_v9.rs` bit-for-bit."""
    evs = list(getattr(recorder, "action_events", None) or [])
    n_evs = len(evs)
    has_pending_disc = state.pending_discard is not None
    void_idx = [SUITS.index(vs) if vs is not None else None for vs in state.void_suits]

    passed_since_ted = [[False] * V7_NUM_TILES for _ in range(4)]
    same_turn_passed = [[False] * V7_NUM_TILES for _ in range(4)]
    last_ted_tile: list[int | None] = [None] * 4
    last_ted_turn = [-1] * 4
    last_ted_turn_of_tile = [[-1] * V7_NUM_TILES for _ in range(4)]
    after_meld_ted = [[False] * V7_NUM_TILES for _ in range(4)]

    won_so_far = [False] * 4
    disc_cnt = [0] * 4
    ted_cnt = [0] * 4
    tsu_streak = [0] * 4
    last_ted_was_mid = [False] * 4
    last_ted_broke_tsu = [False] * 4
    after_meld_nv_ted_cnt = [0] * 4
    void_disc_cnt = [0] * 4
    first_nv_turn = [0] * 4
    recent3_void = [[False, False, False] for _ in range(4)]
    late_void_ted = [False] * 4
    nv_mid_ted_by_suit = [[0, 0, 0] for _ in range(4)]
    nv_disc_by_suit = [[0, 0, 0] for _ in range(4)]
    nv_term_cnt = [0] * 4

    ev_broke_tsu = [False] * n_evs
    ev_claimed = [False] * n_evs
    ev_stage_prog = [1.0] * n_evs
    total_discards_so_far = 0

    for idx, (ev_seat, ev_tile, ev_kind, ev_tsumo, ev_am, _ev_seq) in enumerate(evs):
        p = int(ev_seat)
        ti = int(ev_tile)
        kind = int(ev_kind)

        if kind == 0:
            total_discards_so_far += 1
        ev_stage_prog[idx] = 1.0 - min(total_discards_so_far / 72.0, 1.0)
        same_turn_passed[p] = [False] * V7_NUM_TILES

        if kind == 0 and ti < V7_NUM_TILES:
            suit = ti // 9
            rank = (ti % 9) + 1
            is_void = void_idx[p] == suit
            cur_turn = disc_cnt[p]
            disc_cnt[p] += 1

            recent3_void[p][0] = recent3_void[p][1]
            recent3_void[p][1] = recent3_void[p][2]
            recent3_void[p][2] = is_void

            if is_void:
                void_disc_cnt[p] += 1
            else:
                if first_nv_turn[p] == 0:
                    first_nv_turn[p] = cur_turn + 1
                nv_disc_by_suit[p][suit] += 1
                if rank == 1 or rank == 9:
                    nv_term_cnt[p] += 1

            if ev_tsumo:
                tsu_streak[p] += 1
            else:
                broke = tsu_streak[p] >= 2
                ev_broke_tsu[idx] = broke
                tsu_streak[p] = 0
                ted_cnt[p] += 1
                last_ted_tile[p] = ti
                last_ted_turn[p] = cur_turn
                last_ted_turn_of_tile[p][ti] = cur_turn
                last_ted_was_mid[p] = 3 <= rank <= 7
                last_ted_broke_tsu[p] = broke
                passed_since_ted[p] = [False] * V7_NUM_TILES
                if ev_am:
                    after_meld_ted[p][ti] = True
                    if not is_void:
                        after_meld_nv_ted_cnt[p] += 1
                if is_void and cur_turn >= 6:
                    late_void_ted[p] = True
                if (not is_void) and (3 <= rank <= 7):
                    nv_mid_ted_by_suit[p][suit] += 1

            claimer: int | None = None
            if idx + 1 < n_evs:
                n_seat, n_tile, n_kind, *_ = evs[idx + 1]
                if int(n_kind) in (1, 2, 5) and int(n_tile) == ti and int(n_seat) != p:
                    ev_claimed[idx] = True
                    claimer = int(n_seat)

            is_unresolved = has_pending_disc and (idx + 1 == n_evs)
            if not is_unresolved:
                for s in range(4):
                    if s == p or won_so_far[s] or claimer == s:
                        continue
                    passed_since_ted[s][ti] = True
                    same_turn_passed[s][ti] = True
        elif kind in (1, 2, 3, 4):
            passed_since_ted[p] = [False] * V7_NUM_TILES
            tsu_streak[p] = 0
        elif kind in (5, 6):
            won_so_far[p] = True

    swap_done = state.phase != "swap_three"
    swap_receiver = (viewer - state.swap_direction) % 4
    swap_giver = (viewer + state.swap_direction) % 4

    recv_seen = [False] * V7_NUM_TILES
    for rt in state.rivers[swap_receiver]:
        recv_seen[rt.index] = True
    for m in state.hands[swap_receiver].melds:
        if m.tiles:
            recv_seen[m.tiles[0].index] = True

    swap_given_unseen = [0.0] * V7_NUM_TILES
    swap_given_unseen_tiles: list[int] = []
    swap_given_suit: int | None = None
    if swap_done and state.swap_choices[viewer] is not None:
        chosen = state.swap_choices[viewer]
        if chosen:
            swap_given_suit = chosen[0].index // 9
            for t in chosen:
                if not recv_seen[t.index]:
                    swap_given_unseen[t.index] = 1.0
                    swap_given_unseen_tiles.append(t.index)

    swap_recv_suit: int | None = None
    if swap_done and all(c is not None for c in state.swap_choices):
        recv_tiles = state.swap_choices[swap_giver]
        if recv_tiles:
            swap_recv_suit = recv_tiles[0].index // 9
    giver_nonvoid_swap_suit = (
        swap_done
        and swap_recv_suit is not None
        and void_idx[swap_giver] is not None
        and void_idx[swap_giver] != swap_recv_suit
    )

    return {
        "evs": evs,
        "void_idx": void_idx,
        "passed_since_ted": passed_since_ted,
        "same_turn_passed": same_turn_passed,
        "last_ted_tile": last_ted_tile,
        "last_ted_turn": last_ted_turn,
        "last_ted_turn_of_tile": last_ted_turn_of_tile,
        "after_meld_ted": after_meld_ted,
        "disc_cnt": disc_cnt,
        "ted_cnt": ted_cnt,
        "tsu_streak": tsu_streak,
        "last_ted_was_mid": last_ted_was_mid,
        "last_ted_broke_tsu": last_ted_broke_tsu,
        "after_meld_nv_ted_cnt": after_meld_nv_ted_cnt,
        "void_disc_cnt": void_disc_cnt,
        "first_nv_turn": first_nv_turn,
        "recent3_void": recent3_void,
        "late_void_ted": late_void_ted,
        "nv_mid_ted_by_suit": nv_mid_ted_by_suit,
        "nv_disc_by_suit": nv_disc_by_suit,
        "nv_term_cnt": nv_term_cnt,
        "ev_broke_tsu": ev_broke_tsu,
        "ev_claimed": ev_claimed,
        "ev_stage_prog": ev_stage_prog,
        "swap_done": swap_done,
        "swap_receiver": swap_receiver,
        "swap_giver": swap_giver,
        "swap_given_unseen": swap_given_unseen,
        "swap_given_unseen_tiles": swap_given_unseen_tiles,
        "swap_given_suit": swap_given_suit,
        "swap_recv_suit": swap_recv_suit,
        "giver_nonvoid_swap_suit": giver_nonvoid_swap_suit,
    }


def compute_v9_physical_accounting(state, viewer: int) -> tuple[list[int], list[int], list[int]]:
    """Exact 108-tile physical conservation accounting for `encoder.v9` (100% leak-free).

    Separates physical tiles into:
    - `pub_visible[27]`: viewer's own concealed hand + all 4 melds + all 4 rivers
      + each non-viewer self-draw winning tile (+1 once)
      + active pending rob-kong tile if kong_player != viewer (+1 once)
      + each unique resolved rob-kong `(from_player, tile)` (+1 once across multi-robbers).
      Discard wins (incl. multi-ron) are already counted once in `rivers[discarder]`.
    - `opp_public_in_hand[4]`: count of publicly-known tiles still stored inside `hands[p]`
      (1 for non-viewer self-draw winner, 1 for non-viewer pending rob-kong player).
    - `public_in_hand_tile[4]`: tile index (`-1` if none) corresponding to `opp_public_in_hand[p]`.
      Used by v9 Oracle label extraction to subtract the exact already-public tile from unknown labels.
    """
    pub_visible = [0] * V7_NUM_TILES
    viewer_counts = state.hands[viewer].counts
    for t in range(V7_NUM_TILES):
        pub_visible[t] += int(viewer_counts[t])

    for p in range(4):
        for m in state.hands[p].melds:
            if not m.tiles:
                continue
            ti = m.tiles[0].index
            if m.kind is MeldKind.PONG:
                pub_visible[ti] += 3
            elif m.kind is MeldKind.KONG:
                pub_visible[ti] += 4
            else:
                pub_visible[ti] += 1
        for rt in state.rivers[p]:
            pub_visible[rt.index] += 1

    opp_public_in_hand = [0, 0, 0, 0]
    public_in_hand_tile = [-1, -1, -1, -1]
    for p in range(4):
        if p == viewer:
            continue
        wr = state.win_records[p]
        if wr is not None and wr.kind == "self_draw" and wr.tile is not None:
            wt = wr.tile.index
            pub_visible[wt] += 1
            opp_public_in_hand[p] += 1
            public_in_hand_tile[p] = wt

    active_prk: tuple[int, int] | None = None
    if state.pending_rob_kong is not None:
        kp = int(state.pending_rob_kong.kong_player)
        pt = int(state.pending_rob_kong.tile.index)
        active_prk = (kp, pt)
        if kp != viewer:
            pub_visible[pt] += 1
            opp_public_in_hand[kp] += 1
            public_in_hand_tile[kp] = pt

    seen_rob_kongs: set[tuple[int, int]] = set()
    for p in range(4):
        wr = state.win_records[p]
        if wr is not None and wr.kind == "rob_kong" and wr.tile is not None and wr.from_player is not None:
            key = (int(wr.from_player), int(wr.tile.index))
            if active_prk == key or key in seen_rob_kongs:
                continue
            seen_rob_kongs.add(key)
            pub_visible[key[1]] += 1

    return pub_visible, opp_public_in_hand, public_in_hand_tile


def encode_v9_from_game(
    state,
    recorder,
    viewer: int,
    legal_actions: Sequence[Action],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-Python 1:1 mirror of `rust_engine/src/encoder_v9.rs` (Gen6 Universal Sequential Belief).

    100% leak-free with exact 108-tile physical conservation (`sum(4 - pub_visible) == wall + sum(unk_opp)`).
    Returns:
    `(tile_obs [27,60], opp_obs [3,28], global_obs [56], seq_tiles [128], seq_meta [128,18], legal_mask [637])`.
    """
    import math

    v8_tile, global_obs, seq_tiles, v8_seq_meta, legal_mask = encode_v8_from_game(
        state, recorder, viewer, legal_actions
    )
    tile_obs = np.zeros((V7_NUM_TILES, V9_TILE_DIM), dtype=np.float32)
    tile_obs[:, :V8_TILE_DIM] = v8_tile
    opp_obs = np.zeros((3, V9_OPP_DIM), dtype=np.float32)
    seq_meta = np.zeros((V9_SEQ_LEN, V9_SEQ_META_DIM), dtype=np.float32)
    seq_meta[:, :V8_SEQ_META_DIM] = v8_seq_meta

    pub_visible, opp_public_in_hand, _ = compute_v9_physical_accounting(state, viewer)
    a = _analyze_v9_public_timeline(state, recorder, viewer)
    void_idx = a["void_idx"]

    # Overwrite exact visible/unknown counts in tile_obs[5..10] and fill tile_obs[42..60]
    for t in range(V7_NUM_TILES):
        vc = min(4, pub_visible[t])
        tile_obs[t, 5] = 1.0 if vc >= 1 else 0.0
        tile_obs[t, 6] = 1.0 if vc >= 2 else 0.0
        tile_obs[t, 7] = 1.0 if vc >= 3 else 0.0
        tile_obs[t, 8] = 1.0 if vc >= 4 else 0.0
        tile_obs[t, 9] = (4 - vc) * 0.25

        suit = t // 9
        for r in range(3):
            op = (viewer + 1 + r) % 4
            tile_obs[t, 42 + r] = 1.0 if (a["passed_since_ted"][op][t] and not state.won[op]) else 0.0
            tile_obs[t, 45 + r] = 1.0 if (a["same_turn_passed"][op][t] and not state.won[op]) else 0.0
            tile_obs[t, 48 + r] = 1.0 if a["last_ted_tile"][op] == t else 0.0
            lt = a["last_ted_turn_of_tile"][op][t]
            if lt >= 0 and a["disc_cnt"][op] > 0:
                delta = max(0, a["disc_cnt"][op] - 1 - lt)
                tile_obs[t, 51 + r] = float(math.exp(-delta / 4.0))
            tile_obs[t, 54 + r] = 1.0 if a["after_meld_ted"][op][t] else 0.0
        tile_obs[t, 57] = a["swap_given_unseen"][t]
        tile_obs[t, 58] = 1.0 if (a["giver_nonvoid_swap_suit"] and a["swap_recv_suit"] == suit) else 0.0
        tile_obs[t, 59] = tile_obs[t, 8]

    # Fill opp_obs[3, 28]
    for r in range(3):
        op = (viewer + 1 + r) % 4
        o = opp_obs[r]
        o[0] = min(a["tsu_streak"][op] / 8.0, 1.5)
        o[1] = 1.0 if a["tsu_streak"][op] >= 3 else 0.0
        o[2] = 1.0 if a["tsu_streak"][op] >= 5 else 0.0
        turns_since_ted = (
            max(0, a["disc_cnt"][op] - 1 - a["last_ted_turn"][op])
            if a["last_ted_turn"][op] >= 0
            else a["disc_cnt"][op]
        )
        o[3] = min(turns_since_ted / 8.0, 1.5)
        o[4] = 1.0 if a["last_ted_was_mid"][op] else 0.0
        o[5] = 1.0 if a["last_ted_broke_tsu"][op] else 0.0
        o[6] = a["ted_cnt"][op] / max(1, a["disc_cnt"][op])
        o[7] = min(a["after_meld_nv_ted_cnt"][op] / 4.0, 1.5)

        o[8] = min(a["void_disc_cnt"][op] / 6.0, 1.5)
        o[9] = min(a["first_nv_turn"][op] / 12.0, 1.5)
        o[10] = 1.0 if any(a["recent3_void"][op]) else 0.0
        o[11] = 1.0 if a["late_void_ted"][op] else 0.0
        for s in range(3):
            o[12 + s] = min(a["nv_mid_ted_by_suit"][op][s] / 4.0, 1.5)
        nv_tot = sum(a["nv_disc_by_suit"][op])
        nv_max = max(a["nv_disc_by_suit"][op])
        o[15] = (nv_max / nv_tot) if nv_tot > 0 else 0.0
        n_melds = len(state.hands[op].melds)
        o[16] = (a["nv_term_cnt"][op] / nv_tot) if (n_melds == 0 and nv_tot > 0) else 0.0

        is_recv = a["swap_done"] and op == a["swap_receiver"]
        is_giver = a["swap_done"] and op == a["swap_giver"]
        o[17] = 1.0 if is_recv else 0.0
        o[18] = (len(a["swap_given_unseen_tiles"]) / 3.0) if is_recv else 0.0
        o[19] = 1.0 if (is_recv and a["swap_given_suit"] is not None and void_idx[op] == a["swap_given_suit"]) else 0.0
        o[20] = 1.0 if is_giver else 0.0
        o[21] = 1.0 if (is_giver and a["giver_nonvoid_swap_suit"]) else 0.0

        pong_c = sum(1 for m in state.hands[op].melds if m.kind is MeldKind.PONG)
        kong_c = sum(1 for m in state.hands[op].melds if m.kind is MeldKind.KONG)
        meld_suits = {m.tiles[0].index // 9 for m in state.hands[op].melds if m.tiles}
        o[22] = pong_c * 0.25
        o[23] = kong_c * 0.25
        o[24] = 1.0 if (n_melds > 0 and len(meld_suits) == 1) else 0.0
        passed_cnt = 0 if state.won[op] else sum(1 for b in a["passed_since_ted"][op] if b)
        o[25] = min(passed_cnt / 12.0, 1.5)
        unk_sz = max(0, state.hands[op].size - opp_public_in_hand[op])
        unk_sz_norm = unk_sz / 14.0
        global_obs[20 + r] = unk_sz_norm
        o[26] = unk_sz_norm
        o[27] = 1.0 if state.won[op] else 0.0

    # Fill seq_meta[14..18]
    evs = a["evs"]
    n_evs = len(evs)
    start = max(0, n_evs - V9_SEQ_LEN)
    for i, orig_idx in enumerate(range(start, n_evs)):
        ev_seat, ev_tile, *_ = evs[orig_idx]
        ti = int(ev_tile)
        is_void = ti < V7_NUM_TILES and void_idx[int(ev_seat)] == (ti // 9)
        seq_meta[i, 14] = 1.0 if is_void else 0.0
        seq_meta[i, 15] = 1.0 if a["ev_broke_tsu"][orig_idx] else 0.0
        seq_meta[i, 16] = 1.0 if a["ev_claimed"][orig_idx] else 0.0
        seq_meta[i, 17] = float(a["ev_stage_prog"][orig_idx])

    return tile_obs, opp_obs, global_obs, seq_tiles, seq_meta, legal_mask


def extract_public_opponent_evidence_tags(state, recorder, viewer: int) -> dict[int, list[str]]:
    """Extract concise, 100% public human-readable opponent reading evidence tags per relative seat 1..3."""
    from assistant.tiles import label as tile_label, suit_label
    from engine.tiles import Tile

    a = _analyze_v9_public_timeline(state, recorder, viewer)
    suit_codes = ("W", "T", "B")
    tags_by_rel: dict[int, list[str]] = {}
    for r in range(3):
        op = (viewer + 1 + r) % 4
        tags: list[str] = []
        if state.won[op]:
            tags_by_rel[r + 1] = ["已胡离场"]
            continue
        ts = a["tsu_streak"][op]
        if ts >= 3:
            tags.append(f"连摸切 {ts} 巡")
        lt = a["last_ted_tile"][op]
        if lt is not None and a["last_ted_broke_tsu"][op]:
            tags.append(f"久摸切后突手切 {tile_label(tile_to_str(Tile.from_index(lt)))}")
        if a["swap_done"] and op == a["swap_receiver"] and a["swap_given_unseen_tiles"]:
            s_lbl = suit_label(suit_codes[a["swap_given_suit"]]) if a["swap_given_suit"] is not None else ""
            tags.append(f"我换出3张{s_lbl}未现{len(a['swap_given_unseen_tiles'])}张")
        if a["swap_done"] and op == a["swap_giver"] and a["giver_nonvoid_swap_suit"] and a["swap_recv_suit"] is not None:
            s_lbl = suit_label(suit_codes[a["swap_recv_suit"]])
            tags.append(f"换给我{s_lbl}却缺他门")
        passed_tiles = [t for t in range(V7_NUM_TILES) if a["passed_since_ted"][op][t]]
        if len(passed_tiles) >= 3:
            tags.append(f"手切后已绕过 {len(passed_tiles)} 种牌")
        tags_by_rel[r + 1] = tags[:3]
    return tags_by_rel


class TileSeqPolicy:
    """Policy wrapper for `TileSeqNet` evaluated via lockstep `mahjong_rust.RustGame` (auto v7/v8/v9)."""

    uses_rust_v7 = True

    def __init__(
        self,
        checkpoint_path: Path | str,
        device: str = "cpu",
        stochastic: bool = False,
        temperature: float = 1.0,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        self.stochastic = bool(stochastic)
        self.temperature = float(temperature)
        self.model, self.meta = load_tile_seq_model(self.checkpoint_path, self.device)
        self.is_v9 = bool(self.model.config.is_v9)
        self.is_v8 = bool(self.model.config.is_v8)

    @torch.no_grad()
    def choose_index_from_rust(self, rs_game, actor: int) -> int:
        """Select a legal 637-action index directly from `mahjong_rust.RustGame`."""
        opp_obs = None
        if self.is_v9:
            tile_f, opp_f, glob_f, seq_t, seq_m, mask_b = rs_game.encode_v9(actor)
            t_dim, g_dim, s_len, s_meta = V9_TILE_DIM, V9_GLOBAL_DIM, V9_SEQ_LEN, V9_SEQ_META_DIM
            opp_obs = torch.from_numpy(
                np.asarray(opp_f, dtype=np.float32).reshape(1, 3, V9_OPP_DIM)
            ).to(self.device)
        elif self.is_v8:
            tile_f, glob_f, seq_t, seq_m, mask_b = rs_game.encode_v8(actor)
            t_dim, g_dim, s_len, s_meta = V8_TILE_DIM, V8_GLOBAL_DIM, V8_SEQ_LEN, V8_SEQ_META_DIM
        else:
            tile_f, glob_f, seq_t, seq_m, mask_b = rs_game.encode_v7(actor)
            t_dim, g_dim, s_len, s_meta = V7_TILE_DIM, V7_GLOBAL_DIM, V7_SEQ_LEN, V7_SEQ_META_DIM

        tile_obs = torch.from_numpy(
            np.asarray(tile_f, dtype=np.float32).reshape(1, V7_NUM_TILES, t_dim)
        ).to(self.device)
        global_obs = torch.from_numpy(
            np.asarray(glob_f, dtype=np.float32).reshape(1, g_dim)
        ).to(self.device)
        seq_tiles = torch.from_numpy(
            np.asarray(seq_t, dtype=np.int64).reshape(1, s_len)
        ).to(self.device)
        seq_meta = torch.from_numpy(
            np.asarray(seq_m, dtype=np.float32).reshape(1, s_len, s_meta)
        ).to(self.device)
        legal_mask = torch.from_numpy(
            np.asarray(mask_b, dtype=np.bool_).reshape(1, V7_ACTION_SIZE)
        ).to(self.device)

        out = self.model(tile_obs, global_obs, seq_tiles, seq_meta, legal_mask=legal_mask, opp_obs=opp_obs)
        logits = out.policy_logits[0]
        if self.stochastic and self.temperature > 0.0:
            probs = torch.softmax(logits / self.temperature, dim=-1)
            return int(torch.multinomial(probs, 1).item())
        return int(torch.argmax(logits).item())

    def choose_from_rust(self, rs_game, actor: int, legal_actions: Sequence[Action]) -> Action:
        """Select a Python `Action` from `legal_actions` using `RustGame.encode_v7/v8/v9`."""
        if len(legal_actions) == 1:
            return legal_actions[0]
        idx = self.choose_index_from_rust(rs_game, actor)
        for act in legal_actions:
            if engine_action_to_index(act) == idx:
                return act
        raise RuntimeError(
            f"Rust/Python legal action mismatch for actor={actor}: rust picked idx={idx}, "
            f"python legal={[engine_action_to_index(a) for a in legal_actions]}"
        )

    @torch.no_grad()
    def _infer_tensors(
        self,
        tile_np: np.ndarray,
        glob_np: np.ndarray,
        seq_t_np: np.ndarray,
        seq_m_np: np.ndarray,
        mask_np: np.ndarray,
        opp_np: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, float]:
        tile_obs = torch.from_numpy(tile_np).unsqueeze(0).to(self.device)
        global_obs = torch.from_numpy(glob_np).unsqueeze(0).to(self.device)
        seq_tiles = torch.from_numpy(seq_t_np).unsqueeze(0).to(self.device)
        seq_meta = torch.from_numpy(seq_m_np).unsqueeze(0).to(self.device)
        legal_mask = torch.from_numpy(mask_np).unsqueeze(0).to(self.device)
        opp_obs = torch.from_numpy(opp_np).unsqueeze(0).to(self.device) if opp_np is not None else None
        out = self.model(tile_obs, global_obs, seq_tiles, seq_meta, legal_mask=legal_mask, opp_obs=opp_obs)
        return out.policy_logits[0], float(out.value[0].item())

    def encode_from_game(
        self,
        engine_state,
        recorder,
        actor: int,
        legal_actions: Sequence[Action],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Unified v7/v8/v9 encoding returning `(tile, glob, seq_t, seq_m, mask, opp_or_None)`."""
        if self.is_v9:
            t_np, o_np, g_np, st_np, sm_np, m_np = encode_v9_from_game(
                engine_state, recorder, actor, legal_actions
            )
            return t_np, g_np, st_np, sm_np, m_np, o_np
        enc_fn = encode_v8_from_game if self.is_v8 else encode_v7_from_game
        t_np, g_np, st_np, sm_np, m_np = enc_fn(engine_state, recorder, actor, legal_actions)
        return t_np, g_np, st_np, sm_np, m_np, None

    @torch.no_grad()
    def infer_from_game(
        self,
        engine_state,
        recorder,
        actor: int,
        legal_actions: Sequence[Action],
    ) -> tuple[torch.Tensor, float]:
        """Unified v7/v8/v9 single-state inference returning `(policy_logits [637], value_norm)`."""
        t_np, g_np, st_np, sm_np, m_np, o_np = self.encode_from_game(
            engine_state, recorder, actor, legal_actions
        )
        return self._infer_tensors(t_np, g_np, st_np, sm_np, m_np, opp_np=o_np)

    def choose_from_game(
        self,
        engine_state,
        recorder,
        actor: int,
        legal_actions: Sequence[Action],
    ) -> Action:
        """Select a Python `Action` directly from Python `GameState` + `PublicRecorder`."""
        if len(legal_actions) == 1:
            return legal_actions[0]
        logits, _val = self.infer_from_game(engine_state, recorder, actor, legal_actions)
        if self.stochastic and self.temperature > 0.0:
            probs = torch.softmax(logits / self.temperature, dim=-1)
            idx = int(torch.multinomial(probs, 1).item())
        else:
            idx = int(torch.argmax(logits).item())
        for act in legal_actions:
            if engine_action_to_index(act) == idx:
                return act
        return legal_actions[0]

    def advise_from_game(
        self,
        engine_state,
        recorder,
        actor: int,
        legal_actions: Sequence[Action],
        *,
        top_k: int = 3,
        model_name: str = "v7 PPO",
    ) -> dict:
        """Return Top-K legal action probabilities + expected score (pts) for the advisor UI."""
        if not legal_actions:
            return {}
        logits, val_norm = self.infer_from_game(engine_state, recorder, actor, legal_actions)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()

        by_idx: dict[int, Action] = {}
        for act in legal_actions:
            idx = engine_action_to_index(act)
            if idx not in by_idx:
                by_idx[idx] = act

        ranked = sorted(by_idx.items(), key=lambda kv: float(probs[kv[0]]), reverse=True)
        top_items = []
        for idx, act in ranked[:top_k]:
            p = float(probs[idx])
            item = {
                "label": _action_human_label(act, engine_state.last_drawn[actor]),
                "kind": act.kind.value,
                "prob": round(p, 4),
                "tile": None if act.tile is None else tile_to_str(act.tile),
                "suit": None if act.suit is None else act.suit.value,
                "tiles": [tile_to_str(t) for t in sorted(act.tiles, key=lambda x: x.index)] if act.tiles else None,
            }
            top_items.append(item)

        upd = self.meta.get("update")
        tag = f"{model_name} ({upd}轮)" if upd else model_name
        return {
            "model": tag,
            "value_pts": round(val_norm * 10.0, 2),
            "top": top_items,
            "num_legal": len(by_idx),
        }
