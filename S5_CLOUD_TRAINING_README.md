# 云端训练与执行指南（S4 v2 → S5 v2）

本项目已全面升级为基于新版算牌器（`assistant/`）、`s2.v4.encoder.v6`（1209 维，含中盘防守与对手威胁特征）以及 **`TileCentricNet`**（花色共享 1D-CNN + 跨牌 Transformer）的训练管线。

## 1. S4 v2 监督学习（已完成：`+0.139` 场均分，`72.3%` 胡率）

```bash
python -u tools/train_s4_v2.py \
  --arch tile_centric \
  --data-dir outputs/s4_v7v9_zoo_data/shards \
  --manifest outputs/s4_v7v9_zoo_data/manifest.json \
  --extra-data-dir outputs/s4_v2_dagger_r1 \
  --output-dir cloud_outputs/s4_v2_tile_v6_dagger \
  --cache-dir /tmp/s4_v2_v6_cache \
  --encoder-version v6 \
  --profile-mode clean \
  --epochs 15 \
  --device auto \
  --pipeline cached \
  --reuse-cache
```

## 2. S5 v2 PPO 强化学习（突破 `v7/v9` 手写规则上限）

直接加载 S4 v2 最优权重（复用 Policy + 预热好的 Value 双头），对抗 `v7/v9/v11` 强锚点 + 冻结 S4 + 历史自博弈快照：

```bash
python -u tools/train_s5_v2_ppo.py \
  --init-ckpt /content/drive/MyDrive/mahjong_s4_v2/run_tile_v6_dagger_15ep/checkpoints/best_s4_v2.pt \
  --output-dir /content/drive/MyDrive/mahjong_s5_v2/run_ppo_r1 \
  --updates 400 \
  --episodes-per-update 128 \
  --workers 10 \
  --device auto \
  --resume
```

说明：
- 每 5 轮自动保存断点续训状态（`checkpoints/latest_s5_v2_trainstate.pt`），Colab 断连后直接重新运行同一命令即可续跑。
- 每 25 轮自动保存分身快照（`s5_v2_step_XXXX.pt`）并跑 200 局固定种子对抗 `v7/v9/v11` 摸底，创新高自动存为 `checkpoints/best_s5_v2.pt`。
- 所有 S5 快照与 `best_s5_v2.pt` 与 `S4V2Policy` **100% 同格式**，可直接送入 `run_arena_tournament.py --s4-v2-checkpoint ...` 做 2,400 场正式对比复测。
