"""Arena & inference policy wrapper for `TileSeqNet` + native Rust `encoder.v7`.

Guarantees 100% zero feature skew between training (`RustGame.encode_v7`) and
evaluation (`TileSeqPolicy.choose_from_rust`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from engine.actions import Action
from engine.tiles import tile_to_str
from learning.models.tile_seq_net import (
    V7_ACTION_SIZE,
    V7_GLOBAL_DIM,
    V7_NUM_TILES,
    V7_SEQ_LEN,
    V7_SEQ_META_DIM,
    V7_TILE_DIM,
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


class TileSeqPolicy:
    """Policy wrapper for `TileSeqNet` evaluated via lockstep `mahjong_rust.RustGame`."""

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

    @torch.no_grad()
    def choose_index_from_rust(self, rs_game, actor: int) -> int:
        """Select a legal 637-action index directly from `mahjong_rust.RustGame`."""
        tile_f, glob_f, seq_t, seq_m, mask_b = rs_game.encode_v7(actor)

        tile_obs = torch.from_numpy(
            np.asarray(tile_f, dtype=np.float32).reshape(1, V7_NUM_TILES, V7_TILE_DIM)
        ).to(self.device)
        global_obs = torch.from_numpy(
            np.asarray(glob_f, dtype=np.float32).reshape(1, V7_GLOBAL_DIM)
        ).to(self.device)
        seq_tiles = torch.from_numpy(
            np.asarray(seq_t, dtype=np.int64).reshape(1, V7_SEQ_LEN)
        ).to(self.device)
        seq_meta = torch.from_numpy(
            np.asarray(seq_m, dtype=np.float32).reshape(1, V7_SEQ_LEN, V7_SEQ_META_DIM)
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
        """Select a Python `Action` from `legal_actions` using `RustGame.encode_v7`."""
        if len(legal_actions) == 1:
            return legal_actions[0]
        idx = self.choose_index_from_rust(rs_game, actor)
        for act in legal_actions:
            if engine_action_to_index(act) == idx:
                return act
        # Fallback should never occur when Rust & Python engines are in lockstep
        return legal_actions[0]
