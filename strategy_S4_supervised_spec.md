# S4 v2 监督学习规格说明（Assistant + encoder.v5 + 单主干多任务底座）

本规格取代早期基于 S3 老师、`encoder.v4` 与两阶段独立 `BeliefNet -> PolicyNet` 级联的旧 S4 方案，作为当前项目的唯一监督学习基线设计。

## 1. 核心设计转变

1. **算牌器特征直连（`s2.v4.encoder.v5`，1090 维）**
   - 在原 893 维协议特征基础上，直接接入 `assistant/` 产出的 197 维无泄露推理特征（花色 DP 赢家持牌分布、IPF 牌墙期望与确定张数、残局精确听牌概率、顺子搭子可运行性、换三张锁定下界）。
2. **单主干多任务架构（`learning/models/multitask_net.py`）**
   - 取消旧版“冻结 BeliefNet 再喂 PolicyNet”的两阶段级联，避免双倍推理延迟与级联误差。
   - 采用 **Pre-LN ResNet-MLP**（`LayerNorm + GELU`，默认 `hidden_size=512`、`residual_blocks=6`、`dropout=0.05`），共享主干同时输出 3 类头：
     - **PolicyHead**：带 `legal_mask` 的动作分布（136 维）；
     - **ValueHead**：基于棋谱 `final_scores` 预热局终得分预测（`score / 10.0`，Huber Loss），消除后续 S5 PPO 起步阶段的 Critic 震荡；
     - **AuxBeliefHead**：训练期联合监督未见牌位置、对手听牌与舍牌点炮危险度（权重 `0.30`），用于塑造主干读牌表征；推理期 `include_aux=False` 零开销跳过。
3. **棋力优先的观测配比（解耦棋力与视觉容错）**
   - 默认 `--profile-mode clean`（`85% perfect + 15% light_noise`），不再用 60% 重度残缺噪声破坏算牌器历史线索。
   - 若需对接实景摄像头 OCR，再从 `best_s4_v2.pt` 出发用 `--profile-mode vision_robust --resume-from ...` 做 2~3 epoch 轻量微调。

## 2. 数据来源（v7/v9 顶级导师 + 跨代陪练）

使用 `tools/generate_zoo_sl_data.py`（默认配置）：
- **导师池（仅录导师动作与上帝视角标签）**：`v7_winchoice_det`（50%）+ `v9_flush_push_cal_det`（50%）。
- **陪练池**：`v7_winchoice_rand`、`v9_flush_push_cal_rand`、`v11_astra_rand`、`v6_human_tactics_rand`、`v5_unified_ev_rand`、`v3_goodwait_read_rand`、`s3_plus`。
- **数据规模**：30,000 局（约 150 万~230 万条决策样本），`seed_start=700000`，每条记录包含 `final_scores` 与 `labels`。

## 3. 默认训练超参（`tools/train_s4_v2.py`）

- 优化器：`AdamW(lr=5e-4, weight_decay=1e-4)`
- 调度器：Linear Warmup（5% steps）+ CosineAnnealingLR（`5e-4 -> 1e-5`）
- 梯度裁剪：`max_norm=1.0`
- 训练轮数：`15 epochs`，按验证集 `non_forced_accuracy` 自动保存 `best_s4_v2.pt`
- 联合损失：`policy_loss (weighted CE) + 0.25 * value_huber_loss + 0.30 * aux_belief_loss`
- 决策加权：强迫局（仅 1 合法动作）`0.1x`；`discard`/`declare_void` `1.5x`；`swap_three` `2.0x`；`pong/pass` 二选一 `2.0x`。

## 4. 验收门槛（进入 S5 v2 前）

1. 测试集非法动作概率质量为 0，零和校验与合法掩码 100% 通过；
2. 独立千局评测（四座轮换）明显超越旧 S4 基准（`64.35%` 胜率、`-0.2805` 均分）并逼近 `v7/v9` 规则池水平；
3. `ValueHead` 在测试集上的 Huber Loss 稳定收敛，无发散现象。
