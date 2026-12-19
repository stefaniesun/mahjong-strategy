"""S4 v2 策略包装: 加载 train_s4_v2 产出的 checkpoint 并直接用于引擎对局。

支持两种架构:
  - `multitask_s4_v2` (MultiTaskNet / MLP)
  - `tile_centric_s4_v2` (TileCentricNet / Suit-CNN + Cross-Tile Transformer)

推理路径与训练保持一致:
  1. 从协议状态去除 belief 字段 (`_without_beliefs`);
  2. 用 checkpoint 指定的 encoder 版本 (v4/v5/v6) 编码;
  3. 单次前向取 masked argmax 的 policy_logits (不计算 value/辅助头)。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from engine.actions import Action
from learning.datasets.dataset_builder import (
    _without_beliefs,
    encode_state_for_version,
    resolve_encoder_version,
)
from learning.models.multitask_net import MultiTaskNet, MultiTaskNetConfig
from learning.models.tile_centric_net import (
    TileCentricNet,
    TileCentricNetConfig,
    build_s4_v2_model_from_checkpoint,
)
from policies.base_policy import BasePolicy
from policies.protocol_actions import action_from_protocol, validate_legal_mask
from state.action_space import action_space_size, index_to_action
from state.protocol import S2ProtocolState

_SUPPORTED_ARCHITECTURES = ("multitask_s4_v2", "tile_centric_s4_v2")


class S4V2Policy(BasePolicy):
    """S4 v2 单主干多任务模型的 对局策略 (支持 MLP 与 TileCentric 两种架构)。"""

    def __init__(self, model_path: str | Path) -> None:
        checkpoint = _load_s4_v2_checkpoint(model_path)
        config_data = checkpoint.get("model_config")
        if not isinstance(config_data, Mapping):
            raise ValueError("S4 v2 checkpoint must include model_config")
        architecture = checkpoint.get("architecture") or "multitask_s4_v2"
        if architecture == "tile_centric_s4_v2":
            config = _build_config(TileCentricNetConfig, config_data)
        else:
            config = _build_config(MultiTaskNetConfig, config_data)
        if config.action_size != action_space_size():
            raise ValueError(
                f"checkpoint action size {config.action_size} is incompatible with {action_space_size()}"
            )
        state_dict = checkpoint.get("state_dict")
        if not isinstance(state_dict, Mapping):
            raise ValueError("S4 v2 checkpoint must include state_dict")
        self.architecture = architecture
        self.config = config
        self.encoder_version = resolve_encoder_version(
            checkpoint.get("encoder_version") or config.encoder_version
        )
        if self.encoder_version != resolve_encoder_version(config.encoder_version):
            raise ValueError(
                f"checkpoint encoder version {self.encoder_version!r} does not match "
                f"model_config encoder_version {config.encoder_version!r}"
            )
        try:
            self.model = build_s4_v2_model_from_checkpoint(dict(checkpoint))
        except (RuntimeError, TypeError, ValueError, KeyError) as exc:
            raise ValueError("S4 v2 checkpoint state_dict is incompatible with model_config") from exc
        self.model.eval()

    def choose_action(self, protocol_state: S2ProtocolState, legal_mask: Sequence[bool]) -> Action:
        validate_legal_mask(legal_mask)
        cleaned = _without_beliefs(protocol_state)
        encoded = encode_state_for_version(cleaned, self.encoder_version)
        if encoded.size != self.config.input_size:
            raise ValueError(
                f"encoded state size {encoded.size} is incompatible with {self.config.input_size}"
            )
        features = torch.tensor([encoded.values], dtype=torch.float32)
        mask = torch.tensor([legal_mask], dtype=torch.bool)
        with torch.no_grad():
            logits = self.model(features, legal_mask=mask, include_aux=False).policy_logits
        action_index = int(logits.argmax(dim=-1).item())
        return action_from_protocol(index_to_action(action_index))


def _build_config(config_cls, config_data: Mapping):
    try:
        return config_cls(**config_data)
    except (TypeError, ValueError) as exc:
        raise ValueError("S4 v2 checkpoint model_config is invalid") from exc


def _load_s4_v2_checkpoint(model_path: str | Path) -> dict[str, object]:
    """Load a tensor-only S4 v2 checkpoint from a caller-supplied path."""
    try:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError("could not load S4 v2 checkpoint") from exc
    if not isinstance(checkpoint, dict):
        raise ValueError("S4 v2 checkpoint must be a dictionary")
    architecture = checkpoint.get("architecture")
    if architecture is not None and architecture not in _SUPPORTED_ARCHITECTURES:
        raise ValueError(f"unsupported S4 v2 checkpoint architecture: {architecture!r}")
    return checkpoint


# Re-export for callers that only need model construction (e.g. DAgger student loading).
__all__ = ["S4V2Policy", "TileCentricNet", "MultiTaskNet", "build_s4_v2_model_from_checkpoint"]
