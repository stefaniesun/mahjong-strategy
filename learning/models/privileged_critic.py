"""Training-only Asymmetric Privileged Critic for `TileSeqNet` PPO self-play.

Architecture principle:
- The deployed Actor (`TileSeqNet`) NEVER sees privileged opponent hands or wall tiles.
- During PPO training, `PrivilegedCritic` consumes `(actor_g.detach(), priv_obs [B, 144])`
  where `priv_obs` encodes the exact concealed opponent hands, remaining wall counts,
  active deal-in waits, and opponent tenpai/pure-suit flags.
- Because `actor_g` is detached, privileged gradients NEVER leak back into the Actor's
  public backbone, while GAE advantages computed from `V_priv` sharply slash Mahjong
  luck variance during policy updates.
- Saved inference/champion checkpoints (`best_v7_ppo.pt`) contain ONLY pure `TileSeqNet`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from assistant.own_hand import fast_shanten_hand, fast_useful_indices
from engine.tiles import SUITS

V7_PRIV_DIM = 144


@dataclass(frozen=True)
class PrivilegedCriticConfig:
    actor_feat_dim: int = 512  # 2 * TileSeqNetConfig.d_model
    priv_dim: int = V7_PRIV_DIM
    hidden_dim: int = 256

    def to_dict(self) -> dict:
        return asdict(self)


class PrivilegedCritic(nn.Module):
    """Lightweight residual MLP value head over `(detached actor features, privileged state)`."""

    def __init__(self, config: PrivilegedCriticConfig | None = None) -> None:
        super().__init__()
        self.config = config or PrivilegedCriticConfig()
        c = self.config
        self.priv_proj = nn.Sequential(
            nn.Linear(c.priv_dim, c.hidden_dim),
            nn.LayerNorm(c.hidden_dim),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(c.actor_feat_dim + c.hidden_dim, c.hidden_dim),
            nn.LayerNorm(c.hidden_dim),
            nn.GELU(),
        )
        self.res_block = nn.Sequential(
            nn.Linear(c.hidden_dim, c.hidden_dim),
            nn.LayerNorm(c.hidden_dim),
            nn.GELU(),
            nn.Linear(c.hidden_dim, c.hidden_dim),
        )
        self.out_norm = nn.LayerNorm(c.hidden_dim)
        self.value_head = nn.Linear(c.hidden_dim, 1)

    def forward(self, actor_g: torch.Tensor, priv_obs: torch.Tensor) -> torch.Tensor:
        # Always detach actor_g so privileged gradients cannot leak into public Actor weights.
        p = self.priv_proj(priv_obs)
        h = self.fuse(torch.cat([actor_g.detach(), p], dim=-1))
        h = self.out_norm(h + self.res_block(h))
        return self.value_head(h).squeeze(-1)


def encode_v7_privileged_from_game(state, viewer: int) -> np.ndarray:
    """Pure-Python 1:1 mirror of `rust_engine/src/encoder_v7.rs::encode_v7_privileged_into`.

    Strictly for training-time Asymmetric Critic (never fed to the Actor).
    Layout (`V7_PRIV_DIM = 144`, float32):
    - `[0..81]`   (3 x 27): relative opponents' concealed hand counts / 4.0 (next, across, prev)
    - `[81..108]` (27):     exact remaining wall counts / 4.0
    - `[108..135]`(27):     binary deal-in threat mask (1.0 if any active opponent waits on tile t)
    - `[135..144]`(3 x 3):  per active opponent: (is_tenpai, is_pure_suit, min(1.0, len(waits)/9.0))
    """
    buf = np.zeros((V7_PRIV_DIM,), dtype=np.float32)

    for rel_idx in range(3):
        opp = (viewer + rel_idx + 1) % 4
        counts = state.hands[opp].counts
        off = rel_idx * 27
        for ti in range(27):
            c = counts[ti]
            if c > 0:
                buf[off + ti] = c * 0.25

    for wt in state.wall:
        buf[81 + wt.index] += 0.25

    if state.phase != "play":
        return buf

    for rel_idx in range(3):
        opp = (viewer + rel_idx + 1) % 4
        if state.won[opp]:
            continue
        hand = state.hands[opp]
        meta_off = 135 + rel_idx * 3

        suits_present: set[int] = set()
        for s_idx in range(3):
            base = s_idx * 9
            if any(hand.counts[base + r] > 0 for r in range(9)):
                suits_present.add(s_idx)
        for m in hand.melds:
            if m.tiles:
                suits_present.add(SUITS.index(m.tiles[0].suit))
        if len(suits_present) == 1:
            buf[meta_off + 1] = 1.0

        void_suit = state.void_suits[opp]
        void_idx = SUITS.index(void_suit) if void_suit is not None else None
        has_void = void_idx is not None and any(hand.counts[void_idx * 9 + r] > 0 for r in range(9))
        if not has_void and sum(hand.counts) % 3 == 1:
            if fast_shanten_hand(hand.counts, len(hand.melds), void_idx) == 0:
                waits = fast_useful_indices(hand.counts, len(hand.melds), void_idx, 0)
                if waits:
                    buf[meta_off] = 1.0
                    buf[meta_off + 2] = min(1.0, len(waits) / 9.0)
                    for wi in waits:
                        buf[108 + wi] = 1.0

    return buf
