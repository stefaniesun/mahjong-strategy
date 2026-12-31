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


class TileSeqPolicy:
    """Policy wrapper for `TileSeqNet` evaluated via lockstep `mahjong_rust.RustGame` (auto v7/v8)."""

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
        self.is_v8 = bool(self.model.config.is_v8)

    @torch.no_grad()
    def choose_index_from_rust(self, rs_game, actor: int) -> int:
        """Select a legal 637-action index directly from `mahjong_rust.RustGame`."""
        if self.is_v8:
            tile_f, glob_f, seq_t, seq_m, mask_b = rs_game.encode_v8(actor)
            g_dim, s_len, s_meta = V8_GLOBAL_DIM, V8_SEQ_LEN, V8_SEQ_META_DIM
        else:
            tile_f, glob_f, seq_t, seq_m, mask_b = rs_game.encode_v7(actor)
            g_dim, s_len, s_meta = V7_GLOBAL_DIM, V7_SEQ_LEN, V7_SEQ_META_DIM

        tile_obs = torch.from_numpy(
            np.asarray(tile_f, dtype=np.float32).reshape(1, V7_NUM_TILES, V8_TILE_DIM)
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

        out = self.model(tile_obs, global_obs, seq_tiles, seq_meta, legal_mask=legal_mask)
        logits = out.policy_logits[0]
        if self.stochastic and self.temperature > 0.0:
            probs = torch.softmax(logits / self.temperature, dim=-1)
            return int(torch.multinomial(probs, 1).item())
        return int(torch.argmax(logits).item())

    def choose_from_rust(self, rs_game, actor: int, legal_actions: Sequence[Action]) -> Action:
        """Select a Python `Action` from `legal_actions` using `RustGame.encode_v7/v8`."""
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
    ) -> tuple[torch.Tensor, float]:
        tile_obs = torch.from_numpy(tile_np).unsqueeze(0).to(self.device)
        global_obs = torch.from_numpy(glob_np).unsqueeze(0).to(self.device)
        seq_tiles = torch.from_numpy(seq_t_np).unsqueeze(0).to(self.device)
        seq_meta = torch.from_numpy(seq_m_np).unsqueeze(0).to(self.device)
        legal_mask = torch.from_numpy(mask_np).unsqueeze(0).to(self.device)
        out = self.model(tile_obs, global_obs, seq_tiles, seq_meta, legal_mask=legal_mask)
        return out.policy_logits[0], float(out.value[0].item())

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
        enc_fn = encode_v8_from_game if self.is_v8 else encode_v7_from_game
        tensors = enc_fn(engine_state, recorder, actor, legal_actions)
        logits, _val = self._infer_tensors(*tensors)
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
        enc_fn = encode_v8_from_game if self.is_v8 else encode_v7_from_game
        tensors = enc_fn(engine_state, recorder, actor, legal_actions)
        logits, val_norm = self._infer_tensors(*tensors)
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
