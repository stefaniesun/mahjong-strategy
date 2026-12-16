# S5 v2 强化学习规格说明（基于 S4 v2 Multi-Task 底座的 PPO 突破）

本规格取代早期基于旧 S4（S3 老师 + 256 维两阶段网络）与 32 局/update 小批量的旧 S5 规划。

## 1. 起点与核心改进

1. **热启动 Actor-Critic（直接加载 `best_s4_v2.pt`）**
   - 直接复用 `MultiTaskNet`（`encoder.v5` 1090 维 + 512×6 Pre-LN ResNet）的共享主干、`PolicyHead` 与已在 30,000 局真实结算分上预热好的 `ValueHead`。
   - 推理/rollout 时关闭 `include_aux=False`，单次前向同时输出策略分布与状态价值，吞吐量较旧两阶段级联翻倍。
2. **增大单次更新批大小以压低麻将高方差**
   - Rollout 批量从旧版 32 局/update 提升至 **128~256 局/update**（或等效梯度累积），配合 GAE（`gamma=0.99, lambda=0.95`）与 `minibatch_size=1024`。
3. **强锚点对手池（防策略遗忘与退化）**
   - 淘汰弱随机/旧 S3 陪练占比，对手池由三部分组成：
     - **Tier-1 规则强锚点（40%）**：`v7_winchoice_det/rand`、`v9_flush_push_cal_det/rand`、`v11_astra_rand`；
     - **S4 v2 冻结参考底座（20%）**：作为稳定标尺与 KL 锚点；
     - **历史 S5 v2 自博弈快照（40%）**：每 25~50 updates 纳新，推动策略超越手写 EV 上限。
4. **保守策略更新与防漂移约束**
   - 学习率：`3e-5 -> 5e-6` 余弦衰减（Critic 可略高于 Actor 或共享温和学习率）；
   - `clip_epsilon=0.10`，`target_kl=0.01`，`ref_kl_coef: 0.04 -> 0.01`（锚定至 `best_s4_v2.pt`）；
   - 每 25 updates 在固定 1,000~2,000 局、四座轮换的评测集上对抗 `v7/v9` 混合池，按**场均分 95% 置信下界**选优。

## 2. 可选 DAgger 过渡（若 S4 v2 与 v7/v9 仍有差距）

若 S4 v2 上桌实战仍存在明显分布偏移，可在进入 S5 v2 PPO 前插入 1 轮轻量 DAgger：
- 让 `best_s4_v2.pt` 实战跑 5,000~10,000 局，由 `v7/v9` 老师对访问到的状态重新标注动作；
- 通过 `tools/train_s4_v2.py --extra-data-dir <dagger_dir> --resume-from best_s4_v2.pt --epochs 3 --learning-rate 1e-4` 轻量微调后再进 PPO。
