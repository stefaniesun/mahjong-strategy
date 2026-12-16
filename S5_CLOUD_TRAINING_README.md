# 云端训练与执行指南（S4 v2 → S5 v2）

本项目已切换至基于新版算牌器（`assistant/`）与 `s2.v4.encoder.v5`（1090 维）的单主干多任务训练路线。详细设计见 `strategy_S4_supervised_spec.md`、`strategy_S5_rl_spec.md` 与 `docs/S4_V7V9_SL_DATA_RUNBOOK.md`。

## 1. 生成 v7/v9 高质量 SL 数据（30,000 局）

```bash
python tools/generate_zoo_sl_data.py \
  --games 30000 \
  --shard-games 500 \
  --seed-start 700000 \
  --out-dir outputs/s4_v7v9_zoo_data \
  --resume
```

## 2. 训练 S4 v2 单主干多任务底座（Policy + Value + AuxBelief）

```bash
python tools/train_s4_v2.py \
  --data-dir outputs/s4_v7v9_zoo_data/shards \
  --manifest outputs/s4_v7v9_zoo_data/manifest.json \
  --output-dir cloud_outputs/s4_v2_v7v9 \
  --encoder-version v5 \
  --profile-mode clean \
  --hidden-size 512 \
  --residual-blocks 6 \
  --epochs 15 \
  --device auto \
  --pipeline cached
```

如需实景 OCR 抗噪版本，在得到 `best_s4_v2.pt` 后执行轻量微调：

```bash
python tools/train_s4_v2.py \
  --data-dir outputs/s4_v7v9_zoo_data/shards \
  --manifest outputs/s4_v7v9_zoo_data/manifest.json \
  --output-dir cloud_outputs/s4_v2_v7v9_vision \
  --encoder-version v5 \
  --profile-mode vision_robust \
  --resume-from cloud_outputs/s4_v2_v7v9/checkpoints/best_s4_v2.pt \
  --epochs 3 \
  --learning-rate 1e-4 \
  --device auto \
  --pipeline cached
```

## 3. 衔接 S5 v2 PPO 强化学习

以 `cloud_outputs/s4_v2_v7v9/checkpoints/best_s4_v2.pt` 作为 S5 v2 的 Actor-Critic 初始化权重，按照 `strategy_S5_rl_spec.md` 的 128~256 局/update 与 `v7/v9/v11` 强锚点对手池启动 PPO 微调。
