"""S4 v2 单主干多任务监督学习训练脚本 (Assistant + encoder.v5 + Policy/Value/AuxBelief)。

相较旧版 S4 两阶段级联管线的核心升级:
1. 单主干 Pre-LN ResNet-MLP (默认 512 维 x 6 层, LayerNorm + GELU), 消除独立 BeliefNet 级联误差与双倍推理延迟;
2. 联合监督三类头:
   - PolicyHead: 合法动作掩码加权交叉熵 (v7/v9 顶级导师标签);
   - ValueHead:  利用棋谱自带 final_scores 预热局终得分预测 (SmoothL1/Huber), 供 S5 v2 PPO 直接冷启动 Critic;
   - AuxBeliefHead: 训练期联合监督未见牌位置/听牌/点炮危险度, 塑造主干读牌表征, 推理期零开销;
3. 现代优化配置: AdamW + Linear Warmup + CosineAnnealingLR + 梯度裁剪 + 验证集 non_forced_accuracy 选优;
4. 棋力优先的观测配比: 默认 clean (85% perfect + 15% light_noise), 不再被 60% 重度残缺噪声拖累算牌器上限;
   需要实景 OCR 容错时, 可从 clean 最优权重出发用 `--profile-mode vision_robust --resume-from ...` 轻量微调。
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Iterator, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from learning.datasets.dataset_builder import (
    BeliefSample,
    DatasetBuildConfig,
    _clean_action,
    _degrade,
    _mask_from_actions,
    _record_state,
    _without_beliefs,
    encode_state_for_version,
    resolve_encoder_version,
)
from learning.models.belief_net import set_torch_seed
from learning.models.multitask_net import MultiTaskNet, MultiTaskNetConfig
from learning.models.tile_centric_net import TileCentricNet, TileCentricNetConfig
from learning.training.train_belief import belief_batch_from_samples
from selfplay.data_recorder import DecisionRecord
from state.action_space import action_space_size, action_to_index
from state.encoder import ENCODER_V5_VERSION, ENCODER_V6_VERSION, ENCODER_VERSION

PROFILE_MODES: dict[str, tuple[tuple[str, ...], tuple[float, ...]]] = {
    "clean": (("perfect", "light_noise"), (0.85, 0.15)),
    "pure": (("perfect",), (1.0,)),
    "vision_robust": (("perfect", "light_noise", "midgame", "heavy"), (0.40, 0.35, 0.15, 0.10)),
}

SCORE_SCALE = 10.0  # 将四川麻将单局结算分缩放到 O(1) 量级以稳定 ValueHead 梯度


@dataclass(frozen=True)
class S4V2Config:
    data_dir: Path
    manifest: Path
    output_dir: Path
    arch: str = "tile_centric"
    encoder_version: str = ENCODER_V6_VERSION
    profile_mode: str = "clean"
    seed: int = 20261215
    batch_size: int = 512
    hidden_size: int = 512
    residual_blocks: int = 6
    d_model: int = 256
    conv_blocks: int = 3
    transformer_layers: int = 3
    num_heads: int = 8
    dropout: float = 0.05
    learning_rate: float = 5e-4
    min_learning_rate: float = 1e-5
    weight_decay: float = 1e-4
    warmup_ratio: float = 0.05
    grad_clip: float = 1.0
    epochs: int = 15
    value_loss_weight: float = 0.25
    aux_belief_weight: float = 0.30
    eval_samples: int = 30000
    device: str = "auto"
    workers: int = 0
    pipeline: str = "cached"
    cache_dir: Path | None = None
    reuse_cache: bool = False
    keep_cache: bool = False
    resume_from: Path | None = None
    extra_data_dirs: tuple[str, ...] = ()


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(name)


def _stable_int(*values: object) -> int:
    text = "|".join(str(value) for value in values)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def _split_name(game_id: str, seed: int) -> str:
    bucket = _stable_int("split", seed, game_id) % 100
    return "train" if bucket < 90 else "val" if bucket < 95 else "test"


def _sample_weight(action_kind: str, legal_action_count: int, is_pong_pass: bool) -> float:
    weight = 0.1 if legal_action_count == 1 else 1.0
    weight *= {"discard": 1.5, "swap_three": 2.0, "declare_void": 1.5}.get(action_kind, 1.0)
    if is_pong_pass:
        weight *= 2.0
    return weight


def _profile_config(
    record: DecisionRecord, seed: int, epoch: int, profile_mode: str, encoder_version: str
) -> DatasetBuildConfig:
    profiles, weights = PROFILE_MODES[profile_mode]
    rng = random.Random(_stable_int("profile", seed, epoch, record.game_id, record.step, record.player))
    profile = rng.choices(profiles, weights=weights, k=1)[0]
    degradation_seed = _stable_int("degradation", seed, epoch, record.game_id) % (2**31)
    return DatasetBuildConfig(seed=degradation_seed, degradation_profile=profile, encoder_version=encoder_version)


def _load_one_manifest(data_dir: Path, manifest_path: Path) -> tuple[list[Path], dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("games", 0) <= 0:
        raise ValueError(f"manifest has no games: {manifest_path}")
    if manifest.get("schema") != "s2.v4":
        raise ValueError(f"unsupported dataset schema: {manifest.get('schema')}")
    paths: list[Path] = []
    for shard in manifest.get("shards", []):
        path = data_dir / shard["data_file"]
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != int(shard["bytes"]):
            raise ValueError(f"shard size mismatch: {path}")
        paths.append(path)
    if not paths:
        raise ValueError(f"manifest has no shards: {manifest_path}")
    return paths, manifest


def _load_manifest(config: S4V2Config) -> tuple[list[Path], dict[str, Any]]:
    paths, manifest = _load_one_manifest(config.data_dir, config.manifest)
    extra_manifests: list[dict[str, Any]] = []
    for extra_dir in config.extra_data_dirs:
        p = Path(extra_dir)
        extra_paths, extra_manifest = _load_one_manifest(p / "shards", p / "manifest.json")
        paths.extend(extra_paths)
        extra_manifests.append(extra_manifest)
    if extra_manifests:
        merged = dict(manifest)
        merged["games"] = manifest["games"] + sum(m["games"] for m in extra_manifests)
        merged["decision_records"] = manifest["decision_records"] + sum(m["decision_records"] for m in extra_manifests)
        merged["compressed_bytes"] = manifest["compressed_bytes"] + sum(m["compressed_bytes"] for m in extra_manifests)
        merged["dataset_fingerprint"] = hashlib.sha256(
            "|".join([manifest["dataset_fingerprint"]] + [m["dataset_fingerprint"] for m in extra_manifests]).encode()
        ).hexdigest()
        manifest = merged
    return paths, manifest


def _iter_records(paths: Sequence[Path]) -> Iterator[DecisionRecord]:
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    yield DecisionRecord.from_dict(json.loads(line))


def _iter_split(paths: Sequence[Path], split: str, seed: int) -> Iterator[DecisionRecord]:
    for record in _iter_records(paths):
        if _split_name(record.game_id, seed) == split:
            yield record


def _encode_records_to_arrays(
    records: Sequence[DecisionRecord],
    seed: int,
    epoch: int,
    profile_mode: str,
    encoder_version: str,
) -> dict[str, np.ndarray]:
    belief_samples: list[BeliefSample] = []
    action_targets: list[int] = []
    legal_masks: list[tuple[bool, ...]] = []
    weights: list[float] = []
    value_targets: list[float] = []
    non_forced: list[bool] = []

    for record in records:
        cfg = _profile_config(record, seed, epoch, profile_mode, encoder_version)
        state = _degrade(_record_state(record), cfg, record)
        clean_state = _without_beliefs(state)
        encoded = encode_state_for_version(clean_state, encoder_version)

        action = _clean_action(record.action)
        legal_actions = [_clean_action(item) for item in record.legal_actions]
        mask = _mask_from_actions(record.legal_actions)
        action_index = action_to_index(action)
        if not mask[action_index]:
            raise ValueError(f"record action outside legal mask: game={record.game_id} step={record.step}")
        legal_count = sum(mask)
        legal_kinds = {item["kind"] for item in legal_actions}
        is_pong_pass = {"pong", "pass"}.issubset(legal_kinds)

        belief_samples.append(
            BeliefSample(
                game_id=record.game_id,
                step=record.step,
                player=record.player,
                phase=record.phase,
                encoded=encoded,
                labels=dict(record.labels),
                degradation_profile=cfg.degradation_profile,
            )
        )
        action_targets.append(action_index)
        legal_masks.append(mask)
        weights.append(_sample_weight(str(action["kind"]), legal_count, is_pong_pass))
        score = float(record.final_scores[record.player]) if record.final_scores else 0.0
        value_targets.append(score / SCORE_SCALE)
        non_forced.append(legal_count > 1)

    belief_batch = belief_batch_from_samples(belief_samples)
    return {
        "features": belief_batch.features.numpy(),
        "action_targets": np.asarray(action_targets, dtype=np.int64),
        "legal_mask": np.asarray(legal_masks, dtype=np.bool_),
        "weights": np.asarray(weights, dtype=np.float32),
        "value_targets": np.asarray(value_targets, dtype=np.float32),
        "non_forced": np.asarray(non_forced, dtype=np.bool_),
        "tile_targets": belief_batch.tile_location_targets.numpy(),
        "tile_mask": belief_batch.tile_location_mask.numpy(),
        "tenpai_targets": belief_batch.opponent_tenpai_targets.numpy(),
        "tenpai_mask": belief_batch.opponent_tenpai_mask.numpy(),
        "danger_targets": belief_batch.discard_danger_targets.numpy(),
        "danger_mask": belief_batch.discard_danger_mask.numpy(),
    }


_WORKER_CHUNK = 8192


def _worker_init() -> None:
    torch.set_num_threads(1)


def _encode_shard_worker(args: tuple[str, int, int, str, str, str]) -> tuple[str, int]:
    shard_path, seed, epoch, cache_file, profile_mode, encoder_version = args
    chunks: list[dict[str, np.ndarray]] = []
    buffer: list[DecisionRecord] = []

    def flush() -> None:
        if not buffer:
            return
        chunks.append(_encode_records_to_arrays(buffer, seed, epoch, profile_mode, encoder_version))
        buffer.clear()

    with gzip.open(Path(shard_path), "rt", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            record = DecisionRecord.from_dict(json.loads(line))
            if _split_name(record.game_id, seed) == "train":
                buffer.append(record)
                if len(buffer) >= _WORKER_CHUNK:
                    flush()
    flush()
    merged = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]} if chunks else {}
    np.savez(cache_file, **merged)
    return cache_file, int(merged["features"].shape[0]) if merged else 0


def _build_epoch_cache(
    paths: Sequence[Path], config: S4V2Config, epoch: int, cache_dir: Path
) -> list[Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = "shared" if config.reuse_cache else f"e{epoch}"
    out_files = [cache_dir / f"s4v2_{tag}_{idx:03d}.npz" for idx in range(len(paths))]
    if config.reuse_cache and all(f.is_file() and f.stat().st_size > 0 for f in out_files):
        print(f"[cache] epoch {epoch + 1}: reusing {len(out_files)} cached shards from {cache_dir}", flush=True)
        return out_files
    tasks = [
        (
            str(path),
            config.seed,
            0 if config.reuse_cache else epoch,
            str(out_files[idx]),
            config.profile_mode,
            config.encoder_version,
        )
        for idx, path in enumerate(paths)
        if not (config.reuse_cache and out_files[idx].is_file() and out_files[idx].stat().st_size > 0)
    ]
    started = time.perf_counter()
    total = 0
    done = 0
    with mp.Pool(processes=config.workers, initializer=_worker_init) as pool:
        for _, count in pool.imap_unordered(_encode_shard_worker, tasks, chunksize=1):
            total += count
            done += 1
            print(
                f"[cache] epoch {epoch + 1}: {done}/{len(tasks)} shards, {total} samples, {time.perf_counter() - started:.1f}s",
                flush=True,
            )
    print(f"[cache] epoch {epoch + 1}: built {len(tasks)} shards, {total} samples, {time.perf_counter() - started:.1f}s", flush=True)
    return out_files


def _delete_cache(files: Sequence[Path]) -> None:
    for file in files:
        try:
            file.unlink()
        except FileNotFoundError:
            pass


def _compute_losses(
    model: MultiTaskNet,
    batch: dict[str, torch.Tensor],
    value_weight: float,
    aux_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    out = model(batch["features"], legal_mask=batch["legal_mask"], include_aux=True)
    per_sample_ce = F.cross_entropy(out.policy_logits, batch["action_targets"], reduction="none")
    policy_loss = (per_sample_ce * batch["weights"]).sum() / batch["weights"].sum().clamp_min(1e-6)
    value_loss = F.huber_loss(out.value, batch["value_targets"], delta=1.0)

    assert out.tile_location_logits is not None
    assert out.opponent_tenpai_logits is not None
    assert out.discard_danger_logits is not None

    tile_per = -(batch["tile_targets"] * torch.log_softmax(out.tile_location_logits, dim=-1)).sum(-1)
    tile_loss = tile_per[batch["tile_mask"]].mean() if batch["tile_mask"].any() else policy_loss.new_zeros(())
    tenpai_loss = (
        F.binary_cross_entropy_with_logits(
            out.opponent_tenpai_logits[batch["tenpai_mask"]],
            batch["tenpai_targets"][batch["tenpai_mask"]],
        )
        if batch["tenpai_mask"].any()
        else policy_loss.new_zeros(())
    )
    danger_loss = (
        F.binary_cross_entropy_with_logits(
            out.discard_danger_logits[batch["danger_mask"]],
            batch["danger_targets"][batch["danger_mask"]],
        )
        if batch["danger_mask"].any()
        else policy_loss.new_zeros(())
    )
    aux_loss = tile_loss + tenpai_loss + danger_loss
    total_loss = policy_loss + value_weight * value_loss + aux_weight * aux_loss

    preds = out.policy_logits.argmax(dim=-1)
    correct = (preds == batch["action_targets"]).float()
    nf_mask = batch["non_forced"]
    nf_count = int(nf_mask.sum().item())
    nf_correct = float(correct[nf_mask].sum().item()) if nf_count > 0 else 0.0

    stats = {
        "total_loss": float(total_loss.detach().cpu()),
        "policy_loss": float(policy_loss.detach().cpu()),
        "value_loss": float(value_loss.detach().cpu()),
        "aux_loss": float(aux_loss.detach().cpu()),
        "correct": float(correct.sum().item()),
        "nf_correct": nf_correct,
        "nf_count": float(nf_count),
    }
    return total_loss, stats


@torch.no_grad()
def _evaluate(
    model: MultiTaskNet, arrays: dict[str, np.ndarray], batch_size: int, device: torch.device, config: S4V2Config
) -> dict[str, float]:
    model.eval()
    total_rows = int(arrays["features"].shape[0])
    agg = {"total_loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "aux_loss": 0.0, "correct": 0.0, "nf_correct": 0.0, "nf_count": 0.0}
    for start in range(0, total_rows, batch_size):
        end = min(start + batch_size, total_rows)
        batch = {k: torch.from_numpy(v[start:end]).to(device) for k, v in arrays.items()}
        _, stats = _compute_losses(model, batch, config.value_loss_weight, config.aux_belief_weight)
        count = end - start
        for k in ("total_loss", "policy_loss", "value_loss", "aux_loss"):
            agg[k] += stats[k] * count
        for k in ("correct", "nf_correct", "nf_count"):
            agg[k] += stats[k]
    return {
        "samples": float(total_rows),
        "total_loss": agg["total_loss"] / max(1, total_rows),
        "policy_loss": agg["policy_loss"] / max(1, total_rows),
        "value_loss": agg["value_loss"] / max(1, total_rows),
        "aux_loss": agg["aux_loss"] / max(1, total_rows),
        "top1_accuracy": agg["correct"] / max(1, total_rows),
        "non_forced_accuracy": agg["nf_correct"] / max(1.0, agg["nf_count"]),
    }


def _collect_records(paths: Sequence[Path], split: str, seed: int, limit: int) -> list[DecisionRecord]:
    out: list[DecisionRecord] = []
    for record in _iter_split(paths, split, seed):
        out.append(record)
        if len(out) >= limit:
            break
    return out


def _lr_for_step(step: int, total_steps: int, base_lr: float, min_lr: float, warmup_ratio: float) -> float:
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def _config_dict(config: S4V2Config) -> dict[str, Any]:
    return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()}


def run(config: S4V2Config) -> dict[str, Any]:
    config = replace(config, encoder_version=resolve_encoder_version(config.encoder_version))
    if config.workers <= 0:
        config = replace(config, workers=max(1, (os.cpu_count() or 2) - 2))
    cache_dir = config.cache_dir or (config.output_dir / "cache")
    set_torch_seed(config.seed)
    device = _resolve_device(config.device)
    paths, manifest = _load_manifest(config)

    checkpoint_dir = config.output_dir / "checkpoints"
    report_dir = config.output_dir / "reports"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    first_record = next(_iter_split(paths, "train", config.seed))
    probe = _encode_records_to_arrays([first_record], config.seed, 0, config.profile_mode, config.encoder_version)
    input_size = int(probe["features"].shape[1])

    if config.arch == "tile_centric":
        arch_tag = "tile_centric_s4_v2"
        model_config = TileCentricNetConfig(
            input_size=input_size,
            action_size=action_space_size(),
            d_model=config.d_model,
            conv_blocks=config.conv_blocks,
            transformer_layers=config.transformer_layers,
            num_heads=config.num_heads,
            dropout=config.dropout,
            encoder_version=config.encoder_version,
        )
        model = TileCentricNet(model_config).to(device)
    else:
        arch_tag = "multitask_s4_v2"
        model_config = MultiTaskNetConfig(
            input_size=input_size,
            action_size=action_space_size(),
            hidden_size=config.hidden_size,
            residual_blocks=config.residual_blocks,
            dropout=config.dropout,
            encoder_version=config.encoder_version,
        )
        model = MultiTaskNet(model_config).to(device)
    if config.resume_from is not None:
        ckpt = torch.load(config.resume_from, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        print(f"Resumed weights from {config.resume_from}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    val_records = _collect_records(paths, "val", config.seed, config.eval_samples)
    val_arrays = _encode_records_to_arrays(val_records, config.seed, 999, config.profile_mode, config.encoder_version)

    est_train_samples = max(1, int(manifest["decision_records"] * 0.90))
    est_steps_per_epoch = max(1, math.ceil(est_train_samples / config.batch_size))
    total_steps = est_steps_per_epoch * config.epochs

    history: list[dict[str, Any]] = []
    best_val_nf = -1.0
    global_step = 0

    for epoch in range(config.epochs):
        started = time.perf_counter()
        model.train()
        if config.pipeline == "cached":
            cache_files = _build_epoch_cache(paths, config, epoch, cache_dir)

            def _shard_iter() -> Iterator[dict[str, np.ndarray]]:
                for file in cache_files:
                    with np.load(file, allow_pickle=False) as data:
                        if "features" in data:
                            yield {k: data[k] for k in data.files}
        else:
            cache_files = []

            def _shard_iter() -> Iterator[dict[str, np.ndarray]]:
                buf: list[DecisionRecord] = []
                for rec in _iter_split(paths, "train", config.seed):
                    buf.append(rec)
                    if len(buf) >= _WORKER_CHUNK:
                        yield _encode_records_to_arrays(buf, config.seed, epoch, config.profile_mode, config.encoder_version)
                        buf.clear()
                if buf:
                    yield _encode_records_to_arrays(buf, config.seed, epoch, config.profile_mode, config.encoder_version)

        agg = {"total_loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "aux_loss": 0.0, "correct": 0.0, "nf_correct": 0.0, "nf_count": 0.0}
        samples_seen = 0

        for shard_arrays in _shard_iter():
            n = int(shard_arrays["features"].shape[0])
            order = np.arange(n, dtype=np.int64)
            np.random.default_rng(_stable_int(config.seed, epoch, samples_seen)).shuffle(order)
            for start in range(0, n, config.batch_size):
                idx = order[start : start + config.batch_size]
                batch = {k: torch.from_numpy(v[idx]).to(device) for k, v in shard_arrays.items()}
                lr = _lr_for_step(global_step, total_steps, config.learning_rate, config.min_learning_rate, config.warmup_ratio)
                for group in optimizer.param_groups:
                    group["lr"] = lr

                optimizer.zero_grad(set_to_none=True)
                loss, stats = _compute_losses(model, batch, config.value_loss_weight, config.aux_belief_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimizer.step()
                global_step += 1

                count = int(idx.shape[0])
                samples_seen += count
                for k in ("total_loss", "policy_loss", "value_loss", "aux_loss"):
                    agg[k] += stats[k] * count
                for k in ("correct", "nf_correct", "nf_count"):
                    agg[k] += stats[k]

        if not config.reuse_cache:
            _delete_cache(cache_files)
        val_metrics = _evaluate(model, val_arrays, config.batch_size, device, config)
        train_metrics = {
            "epoch": epoch + 1,
            "samples": samples_seen,
            "lr": optimizer.param_groups[0]["lr"],
            "train_policy_loss": agg["policy_loss"] / max(1, samples_seen),
            "train_value_loss": agg["value_loss"] / max(1, samples_seen),
            "train_aux_loss": agg["aux_loss"] / max(1, samples_seen),
            "train_non_forced_acc": agg["nf_correct"] / max(1.0, agg["nf_count"]),
            "val_policy_loss": val_metrics["policy_loss"],
            "val_value_loss": val_metrics["value_loss"],
            "val_non_forced_acc": val_metrics["non_forced_accuracy"],
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        }
        history.append(train_metrics)
        print(
            f"epoch {epoch + 1:02d}/{config.epochs} | "
            f"train_nf={train_metrics['train_non_forced_acc']:.4f} | "
            f"val_nf={train_metrics['val_non_forced_acc']:.4f} | "
            f"val_vloss={train_metrics['val_value_loss']:.4f} | "
            f"lr={train_metrics['lr']:.2e} | {train_metrics['elapsed_seconds']}s",
            flush=True,
        )

        payload = {
            "architecture": arch_tag,
            "model_config": asdict(model.config),
            "encoder_version": config.encoder_version,
            "score_scale": SCORE_SCALE,
            "state_dict": model.state_dict(),
            "training_config": _config_dict(config),
            "metrics": train_metrics,
            "history": history,
            "data_fingerprint": manifest["dataset_fingerprint"],
        }
        torch.save(payload, checkpoint_dir / "latest_s4_v2.pt")
        if train_metrics["val_non_forced_acc"] > best_val_nf:
            best_val_nf = train_metrics["val_non_forced_acc"]
            torch.save(payload, checkpoint_dir / "best_s4_v2.pt")

    best_ckpt = torch.load(checkpoint_dir / "best_s4_v2.pt", map_location=device)
    model.load_state_dict(best_ckpt["state_dict"])
    test_records = _collect_records(paths, "test", config.seed, config.eval_samples)
    test_arrays = _encode_records_to_arrays(test_records, config.seed, 1000, config.profile_mode, config.encoder_version)
    test_metrics = _evaluate(model, test_arrays, config.batch_size, device, config)

    if not config.keep_cache:
        shutil.rmtree(cache_dir, ignore_errors=True)
    report = {
        "architecture": arch_tag,
        "encoder_version": config.encoder_version,
        "profile_mode": config.profile_mode,
        "config": _config_dict(config),
        "data": {k: manifest[k] for k in ("games", "decision_records", "compressed_bytes", "dataset_fingerprint")},
        "best_val_non_forced_acc": best_val_nf,
        "test_metrics": test_metrics,
        "history": history,
        "checkpoints": {
            "best": str(checkpoint_dir / "best_s4_v2.pt"),
            "latest": str(checkpoint_dir / "latest_s4_v2.pt"),
        },
    }
    (report_dir / "s4_v2_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (report_dir / "s4_v2_report.md").write_text(_markdown(report), encoding="utf-8")
    return report


def _markdown(report: dict[str, Any]) -> str:
    test = report["test_metrics"]
    return "\n".join(
        [
            "# S4 v2 Multi-Task Training Report",
            "",
            f"- architecture: `{report['architecture']}`",
            f"- encoder_version: `{report['encoder_version']}`",
            f"- profile_mode: `{report['profile_mode']}`",
            f"- games: {report['data']['games']} | records: {report['data']['decision_records']}",
            f"- best val non-forced accuracy: {report['best_val_non_forced_acc']:.6f}",
            f"- test top-1 accuracy: {test['top1_accuracy']:.6f}",
            f"- test non-forced accuracy: {test['non_forced_accuracy']:.6f}",
            f"- test policy loss: {test['policy_loss']:.6f}",
            f"- test value loss: {test['value_loss']:.6f}",
            f"- test aux belief loss: {test['aux_loss']:.6f}",
            "",
        ]
    )


def _parse_args() -> S4V2Config:
    parser = argparse.ArgumentParser(description="Train S4 v2 single-backbone MultiTaskNet on v7/v9 SL shards.")
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/s4_v7v9_zoo_data/shards"))
    parser.add_argument("--manifest", type=Path, default=Path("outputs/s4_v7v9_zoo_data/manifest.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("cloud_outputs/s4_v2_v7v9"))
    parser.add_argument("--arch", choices=("tile_centric", "mlp"), default="tile_centric", help="模型骨架: tile_centric (Suit-CNN + Tile-Transformer) 或 mlp")
    parser.add_argument("--encoder-version", choices=("v4", "v5", "v6", ENCODER_VERSION, ENCODER_V5_VERSION, ENCODER_V6_VERSION), default=ENCODER_V6_VERSION)
    parser.add_argument("--profile-mode", choices=tuple(PROFILE_MODES.keys()), default="clean")
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--residual-blocks", type=int, default=6)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--conv-blocks", type=int, default=3)
    parser.add_argument("--transformer-layers", type=int, default=3)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--min-learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--value-loss-weight", type=float, default=0.25)
    parser.add_argument("--aux-belief-weight", type=float, default=0.30)
    parser.add_argument("--eval-samples", type=int, default=30000)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--pipeline", choices=("cached", "stream"), default="cached")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--reuse-cache", action="store_true", help="第 1 轮编码落盘后复用分片缓存, 避免每轮重复跑 CPU 算牌编码")
    parser.add_argument("--keep-cache", action="store_true", help="训练结束后保留 cache_dir 供后续复训/调参复用")
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--extra-data-dir", action="append", default=[], dest="extra_data_dirs")
    args = vars(parser.parse_args())
    args["extra_data_dirs"] = tuple(args["extra_data_dirs"])
    args["encoder_version"] = resolve_encoder_version(args["encoder_version"])
    return S4V2Config(**args)


if __name__ == "__main__":
    print(json.dumps(run(_parse_args())["test_metrics"], ensure_ascii=False, indent=2))
