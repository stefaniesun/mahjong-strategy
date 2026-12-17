from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from learning.models.multitask_net import MultiTaskNet, MultiTaskNetConfig, MultiTaskOutput
from state.encoder import ENCODER_V6_VERSION

_NUM_TILES = 27
_SUIT_LEN = 9


@dataclass(frozen=True)
class TileCentricNetConfig:
    input_size: int = 1209
    action_size: int = 637
    d_model: int = 256
    conv_blocks: int = 3
    transformer_layers: int = 3
    num_heads: int = 8
    dropout: float = 0.05
    encoder_version: str = ENCODER_V6_VERSION


class _SuitConvBlock(nn.Module):
    """Pre-LN 1D-Conv residual block shared across all 3 suits (W/T/B) along ranks 1..9."""

    def __init__(self, d_model: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 27, D] -> reshape to [B*3, D, 9] so W/T/B suits share conv weights
        bsz, _, dim = x.shape
        h = self.norm(x).reshape(bsz * 3, _SUIT_LEN, dim).transpose(1, 2)
        h = self.conv2(self.drop(self.act(self.conv1(h))))
        h = h.transpose(1, 2).reshape(bsz, _NUM_TILES, dim)
        return x + h


class _TileTransformerBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention + GELU FFN across all 27 tile tokens."""

    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


def _unpack_encoder_features(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice flat s2.v4.encoder.{v4,v5,v6} vector [B, F] into:
      - tile_feats:   [B, 27, C_tile]  (strictly aligned per tile 0..26)
      - global_feats: [B, C_global]
    """
    bsz, width = features.shape
    x = features.float()

    # 1) Per-tile scalar channels from v4 base (offset verified against state/encoder.py)
    own_hand = x[:, 15:42].unsqueeze(-1)  # [B, 27, 1]
    seen = x[:, 44:71].unsqueeze(-1)  # [B, 27, 1]
    rem = x[:, 73:100].unsqueeze(-1)  # [B, 27, 1]

    # player_void_suits: offset 108, 4 players x [W, T, B, unk, conf] -> broadcast each suit to 9 tiles
    void_ch = []
    for rel in range(4):
        base = 108 + rel * 5
        suit_flags = x[:, base : base + 3]  # [B, 3]
        void_ch.append(suit_flags.unsqueeze(-1).expand(bsz, 3, _SUIT_LEN).reshape(bsz, _NUM_TILES, 1))

    # opponent_discard_counts: offset 263, 3 opps x [27, unk, conf]
    opp_disc = [x[:, 263 + i * 29 : 263 + i * 29 + 27].unsqueeze(-1) for i in range(3)]

    # opponent_discard_phases: offset 350, 3 opps x [27 early, 27 mid, 27 late, unk, conf]
    opp_phases = []
    for i in range(3):
        base = 350 + i * 83
        opp_phases.append(x[:, base : base + 27].unsqueeze(-1))
        opp_phases.append(x[:, base + 27 : base + 54].unsqueeze(-1))
        opp_phases.append(x[:, base + 54 : base + 81].unsqueeze(-1))

    # opponent_meld_tiles: offset 599, 3 opps x [27, unk, conf]
    opp_melds = [x[:, 599 + i * 29 : 599 + i * 29 + 27].unsqueeze(-1) for i in range(3)]

    # last_discards: offset 686, 4 players x [27 one-hot, none, unk, conf]
    last_disc = [x[:, 686 + i * 30 : 686 + i * 30 + 27].unsqueeze(-1) for i in range(4)]

    # candidate_discard_features: offset 810, 27 x 3 (avail, post_shanten, post_useful)
    cand_disc = x[:, 810:891].reshape(bsz, _NUM_TILES, 3)

    tile_parts = [own_hand, seen, rem, *void_ch, *opp_disc, *opp_phases, *opp_melds, *last_disc, cand_disc]

    # v5 assistant per-tile features (offset 893..1090)
    if width >= 1090:
        tile_parts.extend(
            [
                x[:, 893:920].unsqueeze(-1),  # winner_certain
                x[:, 920:947].unsqueeze(-1),  # winner_expected
                x[:, 949:976].unsqueeze(-1),  # wall_expected
                x[:, 976:1003].unsqueeze(-1),  # wall_certain
                x[:, 1005:1032].unsqueeze(-1),  # opp_max_wait_prob
                x[:, 1032:1059].unsqueeze(-1),  # run_capable
                x[:, 1061:1088].unsqueeze(-1),  # swap_floor
            ]
        )

    # v6 assistant mid-game defense per-tile features (offset 1090..1173)
    if width >= 1209:
        tile_parts.extend(
            [
                x[:, 1090:1117].unsqueeze(-1),  # tile_safe_all
                x[:, 1117:1144].unsqueeze(-1),  # tile_max_dealin_prob
                x[:, 1144:1171].unsqueeze(-1),  # tile_total_dealin_prob
            ]
        )

    tile_feats = torch.cat(tile_parts, dim=-1)  # [B, 27, C_tile]

    # 2) Global context features
    global_parts = [
        x[:, 0:15],  # phase(6) + current_player(6) + wall_count(3)
        x[:, 102:128],  # unknown_pool(6) + player_void_suits(20)
        x[:, 248:263],  # observation_summary(5) + rule_config(4) + legal_action_summary(6)
        x[:, 806:810],  # own_hand_shanten(4)
    ]
    if width >= 1209:
        global_parts.append(x[:, 1173:1209])  # opponent_threat_features(36)
    global_feats = torch.cat(global_parts, dim=-1)
    return tile_feats, global_feats


def _feature_channel_sizes(input_size: int) -> tuple[int, int]:
    tile_ch = 29  # 1+1+1+4+3+9+3+4+3
    global_ch = 60  # 15+26+15+4
    if input_size >= 1090:
        tile_ch += 7
    if input_size >= 1209:
        tile_ch += 3
        global_ch += 36
    return tile_ch, global_ch


class TileCentricNet(nn.Module):
    """Suphx/Mortal-inspired Tile-Centric Hybrid Network (Suit-Shared 1D-CNN + Cross-Tile Transformer).

    Directly unpacks flat s2.v4.encoder.{v4,v5,v6} inputs into [B, 27, C_tile] + [B, C_global],
    applies suit-shared convolutions along ranks 1..9 and cross-tile self-attention across all 27 tiles,
    and produces tile-aligned discard/pong/belief logits plus global action/value outputs.
    """

    def __init__(self, config: TileCentricNetConfig) -> None:
        super().__init__()
        self.config = config
        tile_ch, global_ch = _feature_channel_sizes(config.input_size)

        # Fixed rank (1..9) + suit (W/T/B) positional encoding buffer: [1, 27, 12]
        pos = torch.zeros(1, _NUM_TILES, 12, dtype=torch.float32)
        for t in range(_NUM_TILES):
            pos[0, t, t % _SUIT_LEN] = 1.0
            pos[0, t, _SUIT_LEN + (t // _SUIT_LEN)] = 1.0
        self.register_buffer("tile_pos", pos, persistent=False)

        self.tile_proj = nn.Sequential(
            nn.Linear(tile_ch + 12, config.d_model),
            nn.LayerNorm(config.d_model),
            nn.GELU(),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(global_ch, config.d_model),
            nn.LayerNorm(config.d_model),
            nn.GELU(),
            nn.Linear(config.d_model, config.d_model),
        )

        self.conv_blocks = nn.ModuleList(
            [_SuitConvBlock(config.d_model, config.dropout) for _ in range(config.conv_blocks)]
        )
        self.transformer_blocks = nn.ModuleList(
            [
                _TileTransformerBlock(config.d_model, config.num_heads, config.dropout)
                for _ in range(config.transformer_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(config.d_model)

        # Tile-aligned policy heads for discard (0..26) & pong (27..53)
        self.discard_head = nn.Linear(config.d_model, 1)
        self.pong_head = nn.Linear(config.d_model, 1)

        pooled_dim = config.d_model * 3  # mean_pool + max_pool + global_emb
        self.other_action_head = nn.Linear(pooled_dim, config.action_size - 54)
        self.value_head = nn.Linear(pooled_dim, 1)

        # Training-only tile-aligned auxiliary belief heads
        self.tile_location_head = nn.Linear(config.d_model, 4)
        self.discard_danger_head = nn.Linear(config.d_model, 3)
        self.opponent_tenpai_head = nn.Linear(pooled_dim, 3)

    def forward(
        self,
        features: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
        *,
        include_aux: bool = True,
    ) -> MultiTaskOutput:
        tile_feats, global_feats = _unpack_encoder_features(features)
        pos = self.tile_pos.expand(tile_feats.shape[0], -1, -1)
        h = self.tile_proj(torch.cat([tile_feats, pos], dim=-1))  # [B, 27, D]
        g = self.global_proj(global_feats)  # [B, D]
        h = h + g.unsqueeze(1)

        for block in self.conv_blocks:
            h = block(h)
        for block in self.transformer_blocks:
            h = block(h)
        h = self.final_norm(h)  # [B, 27, D]

        mean_pool = h.mean(dim=1)
        max_pool = h.max(dim=1).values
        pooled = torch.cat([mean_pool, max_pool, g], dim=-1)  # [B, 3*D]

        discard_logits = self.discard_head(h).squeeze(-1)  # [B, 27]
        pong_logits = self.pong_head(h).squeeze(-1)  # [B, 27]
        other_logits = self.other_action_head(pooled)  # [B, action_size - 54]
        policy_logits = torch.cat([discard_logits, pong_logits, other_logits], dim=-1)

        if legal_mask is not None:
            if legal_mask.shape != policy_logits.shape:
                raise ValueError("legal_mask shape must match policy_logits shape")
            if not legal_mask.any(dim=-1).all():
                raise ValueError("each sample must have at least one legal action")
            policy_logits = policy_logits.masked_fill(~legal_mask.bool(), torch.finfo(policy_logits.dtype).min)

        value = self.value_head(pooled).squeeze(-1)
        if not include_aux:
            return MultiTaskOutput(policy_logits=policy_logits, value=value)

        return MultiTaskOutput(
            policy_logits=policy_logits,
            value=value,
            tile_location_logits=self.tile_location_head(h),  # [B, 27, 4]
            opponent_tenpai_logits=self.opponent_tenpai_head(pooled),  # [B, 3]
            discard_danger_logits=self.discard_danger_head(h),  # [B, 27, 3]
        )


def build_s4_v2_model_from_checkpoint(ckpt: dict[str, Any]) -> nn.Module:
    """Factory that restores either tile_centric_s4_v2 or multitask_s4_v2 from a checkpoint dict."""
    arch = ckpt.get("architecture")
    if arch == "tile_centric_s4_v2":
        model: nn.Module = TileCentricNet(TileCentricNetConfig(**ckpt["model_config"]))
    elif arch == "multitask_s4_v2":
        model = MultiTaskNet(MultiTaskNetConfig(**ckpt["model_config"]))
    else:
        raise ValueError(f"unsupported S4 v2 checkpoint architecture: {arch!r}")
    model.load_state_dict(ckpt["state_dict"])
    return model
