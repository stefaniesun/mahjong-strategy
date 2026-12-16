from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from state.encoder import ENCODER_V5_VERSION


@dataclass(frozen=True)
class MultiTaskNetConfig:
    input_size: int
    action_size: int
    hidden_size: int = 512
    residual_blocks: int = 6
    dropout: float = 0.05
    encoder_version: str = ENCODER_V5_VERSION


@dataclass(frozen=True)
class MultiTaskOutput:
    policy_logits: torch.Tensor
    value: torch.Tensor
    tile_location_logits: torch.Tensor | None = None
    opponent_tenpai_logits: torch.Tensor | None = None
    discard_danger_logits: torch.Tensor | None = None

    @property
    def policy_probs(self) -> torch.Tensor:
        return torch.softmax(self.policy_logits, dim=-1)


class PreLNResidualBlock(nn.Module):
    """Pre-LayerNorm + GELU residual block suited for mixed sparse/dense card-counting inputs."""

    def __init__(self, hidden_size: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(self.drop(self.act(self.fc1(self.norm(x)))))
        return x + h


class MultiTaskNet(nn.Module):
    """Single-backbone S4 v2 / S5 v2 Actor-Critic network with training-only Belief auxiliary heads.

    - Inference (include_aux=False): single forward pass -> policy_logits + value.
    - Training  (include_aux=True):  jointly supervises policy, final-score value, and auxiliary belief heads.
    """

    def __init__(self, config: MultiTaskNetConfig) -> None:
        super().__init__()
        self.config = config
        self.input_proj = nn.Sequential(
            nn.Linear(config.input_size, config.hidden_size),
            nn.LayerNorm(config.hidden_size),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [PreLNResidualBlock(config.hidden_size, config.dropout) for _ in range(config.residual_blocks)]
        )
        self.final_norm = nn.LayerNorm(config.hidden_size)

        self.policy_head = nn.Linear(config.hidden_size, config.action_size)
        self.value_head = nn.Linear(config.hidden_size, 1)

        # Training-only auxiliary belief heads (zero overhead during inference when include_aux=False)
        self.tile_location_head = nn.Linear(config.hidden_size, 27 * 4)
        self.opponent_tenpai_head = nn.Linear(config.hidden_size, 3)
        self.discard_danger_head = nn.Linear(config.hidden_size, 27 * 3)

    def forward_trunk(self, features: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(features.float())
        for block in self.blocks:
            h = block(h)
        return self.final_norm(h)

    def forward(
        self,
        features: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
        *,
        include_aux: bool = True,
    ) -> MultiTaskOutput:
        hidden = self.forward_trunk(features)
        policy_logits = self.policy_head(hidden)
        if legal_mask is not None:
            if legal_mask.shape != policy_logits.shape:
                raise ValueError("legal_mask shape must match policy_logits shape")
            if not legal_mask.any(dim=-1).all():
                raise ValueError("each sample must have at least one legal action")
            policy_logits = policy_logits.masked_fill(~legal_mask.bool(), torch.finfo(policy_logits.dtype).min)

        value = self.value_head(hidden).squeeze(-1)
        if not include_aux:
            return MultiTaskOutput(policy_logits=policy_logits, value=value)

        batch_size = hidden.shape[0]
        return MultiTaskOutput(
            policy_logits=policy_logits,
            value=value,
            tile_location_logits=self.tile_location_head(hidden).reshape(batch_size, 27, 4),
            opponent_tenpai_logits=self.opponent_tenpai_head(hidden),
            discard_danger_logits=self.discard_danger_head(hidden).reshape(batch_size, 27, 3),
        )
