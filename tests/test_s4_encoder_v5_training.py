"""S4 encoder v5 (1090 维) 训练管线回归测试。

覆盖历史缺陷: LearnedBelief.infer_batch 固定调用默认 v4 encode_state (893 维),
导致 --encoder-version v5 的 policy 阶段立即 RuntimeError, stream / cached 均失败。
"""
from __future__ import annotations

from pathlib import Path

import pytest


pytest.importorskip("torch")


def _mini_v5_dataset(tmp_path: Path) -> Path:
    from tools.generate_zoo_sl_data import generate_dataset

    out_dir = tmp_path / "mini_data"
    # 700049/700050/700051 在默认 seed 下恰好覆盖 train/test/val 三个划分
    generate_dataset(
        games=3,
        seed_start=700049,
        shard_games=3,
        out_dir=out_dir,
        workers=1,
        teachers=["v7_winchoice_det", "v9_flush_push_cal_det"],
        opponents=["v7_winchoice_rand", "s3_plus"],
        resume=False,
    )
    return out_dir


def test_s4_encoder_v5_training_end_to_end_stream_and_cached(tmp_path: Path):
    import torch

    from state.encoder import ENCODER_V5_VERSION, encoding_size_v5
    from tools.cloud_train_s4_50k_cached import TrainingConfig, run

    data_dir = _mini_v5_dataset(tmp_path)
    assert encoding_size_v5() == 1090

    for pipeline, workers in (("stream", 1), ("cached", 2)):
        output_dir = tmp_path / f"out_{pipeline}"
        report = run(
            TrainingConfig(
                data_dir=data_dir / "shards",
                manifest=data_dir / "manifest.json",
                output_dir=output_dir,
                encoder_version="v5",
                belief_epochs=1,
                policy_epochs=1,
                eval_samples=200,
                hidden_size=32,
                residual_blocks=1,
                pipeline=pipeline,
                workers=workers,
                device="cpu",
                batch_size=64,
                inference_batch_size=64,
            )
        )
        belief_checkpoint = torch.load(output_dir / "checkpoints" / "belief_s4.pt", map_location="cpu")
        policy_checkpoint = torch.load(output_dir / "checkpoints" / "policy_s4.pt", map_location="cpu")

        assert belief_checkpoint["encoder_version"] == ENCODER_V5_VERSION
        assert belief_checkpoint["model_config"]["input_size"] == encoding_size_v5()
        assert policy_checkpoint["encoder_version"] == ENCODER_V5_VERSION
        assert policy_checkpoint["model_config"]["input_size"] == encoding_size_v5()
        assert report["policy_metrics"]["samples"] > 0
        assert report["belief_metrics"]["samples"] > 0
