# S4 v2 defense-hard DAgger r2 微调 (v8) 与 S5 v2 PPO r1/r2 实验结果汇总

日期：2026-12-19。本目录归档 `s4_v2_def_r2`（在 tile_centric S4 v2 底座上用 `defense_hard` DAgger 数据 + 回放混合做的 3 轮微调）以及本轮所有相关训练/竞技场评测摘要，供后续方案参考。

## 1. 实验脉络（2026-12-16 ~ 12-19）

| 阶段 | 内容 | 关键产物/结论 |
|---|---|---|
| 回合 A | S4 v2 MLP（v5 编码、30k 纯 SL） | 竞技场 -0.592（seed 200000, 2,400 场） |
| 回合 B | S4 v2 MLP（v6 编码 + 30k SL + 10k DAgger r1） | -0.428；点炮 0.452、重赔 14.9% |
| 回合 C | 上游引入 `TileCentricNet`；上游归档 v7（tile_centric_s4_v2 + v6 + 30k SL + 10k DAgger r1） | 离线 val_nf **0.9349** / test top1 0.9750 / test_nf 0.9369；2,400 场 **+0.139**（胡率 72.3%、点炮 0.419、重赔 12.4%），与 v7/v9/v11 分差均在误差内（不显著） |
| 回合 D | S5 v2 PPO r1（400 updates，从 C 起步，no paired baseline，无 warmup） | 4 策略 4,800 场：s5_v2 − s4_v2 = **−0.021 ± 0.165**；点炮 0.439（变差） |
| 回合 E | S5 v2 PPO r2（400 updates，paired baseline + critic warmup 30；上游 `a0e7035` 新特性） | 4 策略 4,800 场：s5_v2 − s4_v2 = **+0.007 ± 0.163**；点炮 0.437（变差）；eval 最高点 step 225 dRef +0.155±0.163 不显著 |
| 回合 F | DAgger r2 `--focus-mode defense_hard` 采数（10,000 局，seed 1,100,000-1,110,000，学生= C 的 best_s4_v2.pt，老师=v7） | 10,000 局 / 174,044 条 / 20 分片 / 32.4 MB；点炮局 3,335（33.4%）、重赔局 1,369（13.7%）、师生分歧步 9,176 条 |
| 回合 G | **本归档 v8**：`s4_v2_def_r2` 微调（defense DAgger r2 + 回放混合，3 epochs） | 见下；4 策略 4,800 场：def_r2 − s4_v2 = **+0.027 ± 0.170**，点炮 0.437 vs 0.417（变差） |

## 2. 本归档训练（`s4_v2_def_r2`）

- 架构 `tile_centric_s4_v2`，encoder `s2.v4.encoder.v6`（1209 维），profile clean
- 初始化：`--resume-from training_artifacts/S4/v7_20261218_tile_centric_v6_dagger/checkpoints/best_s4_v2.pt`
- 数据：primary `outputs/s4_v2_dagger_r2_defense`（10,000 局 / 174,044 条）+ `--extra-data-dir outputs/s4_v2_def_r2_mix` 回放混合（从 30k 基础数据均匀取 6 分片 3,000 局 + DAgger r1 取 2 分片 1,000 局，共 4,000 局 / 273,291 条 / 8 分片）
  - 回放混合的原因：纯硬局全是点炮/重赔负样本，易造成通用牌效遗忘与 value 头偏置；混合后硬局约占训练样本 35%
  - 数据目录在本地 `outputs/` 下，被 `.gitignore` 忽略未入库；可按下方命令用 `generate_s4v2_dagger_data.py` 重现（seed 固定）
- 超参：epochs 3、lr 1e-4 → 1e-5 cosine、batch 512、d_model 256 / conv 3 / transformer 3 / heads 8、weight_decay 1e-4、dropout 0.05、device cpu、workers 8、cached pipeline（`--reuse-cache --keep-cache`），每 epoch 约 30 分钟（单轮 787 步）
- 权重确实发生更新：相对底座 80 个张量全部变化，max|Δ|=0.026，变化最大的是 `discard_danger_head.weight`（0.0265）等防守相关头
- 指标（新划分：r2 + 回放，与前几轮分布不同，不能和 0.9349 直接横比）：
  - val_nf：epoch1 0.9131 / epoch2 0.9123 / epoch3 0.9135（best）
  - test：top1 0.9662 / non_forced 0.9170 / policy_loss 0.2619 / value_loss 0.1187 / aux_loss 1.3741
  - 训练 nf：0.9407 → 0.9506 → 0.9571

复现命令：

```bash
python tools/train_s4_v2.py --arch tile_centric \
  --data-dir outputs/s4_v2_dagger_r2_defense/shards --manifest outputs/s4_v2_dagger_r2_defense/manifest.json \
  --extra-data-dir outputs/s4_v2_def_r2_mix --output-dir cloud_outputs/s4_v2_def_r2 \
  --cache-dir outputs/s4_v2_def_r2_cache --encoder-version v6 --profile-mode clean \
  --resume-from training_artifacts/S4/v7_20261218_tile_centric_v6_dagger/checkpoints/best_s4_v2.pt \
  --epochs 3 --learning-rate 1e-4 --min-learning-rate 1e-5 --batch-size 512 \
  --d-model 256 --conv-blocks 3 --transformer-layers 3 --num-heads 8 \
  --device cpu --workers 8 --pipeline cached --reuse-cache --keep-cache
```

## 3. 竞技场评测摘要（每份 `evals/*.summary.json` 含完整 leaderboard 与 pairwise）

所有 4 策略评测均为「s4_v2、s5_v2、v7_winchoice_det、v9_flush_push_cal_det」同场轮转；其中 `s5_v2` 槽位放候选模型（s4 底座放 `s4_v2` 槽位）。同 seed 300000 可直接对照。

### 3.1 上次基线 vs 这次（4,800 场，seed 300000，1,200 副 × 4 座，异常局 0）

| 策略 | 场均净分 ±95%CI | 胡率 | 自摸 | 场均点炮 | 重赔≤-6 |
|---|---|---|---|---|---|
| v7_winchoice_det | +0.047 ± 0.115 | 71.2% | 28.8% | 0.409 | 13.0% |
| v9_flush_push_cal_det | +0.030 ± 0.112 | 70.7% | 29.2% | 0.409 | 12.7% |
| **s4_v2_def_r2**（本次，s5_v2 槽） | **−0.022 ± 0.115** | 70.3% | 28.6% | **0.437** | 13.8% |
| s4_v2（底座） | −0.046 ± 0.113 | 70.9% | 29.3% | 0.417 | 14.2% |

同桌配对（1,002 副牌）：`def_r2 − s4_v2 = +0.027 ± 0.170`（bootstrap 95% CI −0.139 ~ +0.197，不显著）。
座位级 4,008 对：净分 +0.033±0.153、胡率 −0.4pp、自摸 +0.5pp、**点炮 +0.7pp（0.429 vs 0.422）**、清一色 +0.35pp、重赔持平（14.1%）。

### 3.2 历次版本对照（全部为 4 策略同 seed 300000，4,800 场；回合 D/E 为历史运行，摘要见 `evals/03_*`、`04_*`）

| 候选 | 候选 − s4_v2（同桌配对） | 候选场均点炮 | 结论 |
|---|---|---|---|
| PPO r1（step 400） | −0.021 ± 0.165 | 0.439 | 无增益 |
| PPO r2（step 225，best） | +0.007 ± 0.163 | 0.437 | 无增益 |
| def_r2（本归档） | +0.027 ± 0.170 | 0.437 | 无增益，点炮略升 |

三者合并仍约 0，且都未降低点炮。

### 3.3 其它运行（不同策略池，仅作参考）

- `evals/01_arena_tile_centric_baseline_2400g`：2,400 场（seed 200000，s4_v2/s4_v5/v7/v9/v11）：tile_centric s4_v2 +0.139，vs v7 −0.101、vs v9 −0.227、vs v11 −0.052（均不显著），vs s4_v5 +1.071。
- `evals/02_arena_ppo_r1_2400g`：2,400 场（同 seed 200000）：s5_v2 +0.148 排第一但配对不显著。
- 4 策略 4,800 场 eval 的噪声很大：4 策略 4,800 场下同分差异 CI 约 ±0.21；PPO 的 200 局/400 局 eval CI 约 ±0.8 / ±0.58。

## 4. 结论与给后续方案的建议

1. **两次 400-step PPO 和一次 defense_hard DAgger 微调实测都没有给 tile_centric S4 v2 带来可证实的实战增益**；防守（点炮）不但没降反而略升。tile_centric S4 v2 底座仍是目前最优（离线 0.975、竞技场与 v7/v9 差距在误差内）。
2. 离线 top1 已 0.966-0.975，离老师很近；瓶颈不再是「识别危险牌」的单步分类，而是**保持胡牌速度同时的弃和/安全牌取舍**这类连续决策，单步 SL（哪怕专采硬局）难以撬动。
3. PPO 预算（400 updates × 128 局 = 5.12 万局）对 3.3M 参数策略明显不足，且本轮实测 `ref_kl` 后期 0.02-0.05、稳定贴合参考模型，策略几乎没有离参考底座远；若继续 RL，建议优先考虑：大幅提高 update 预算、降低 `entropy_coef`（0.005 → 0.001）、放宽 `target_kl`、以及扩大 rollout 并行度（本机 CPU 8 worker 已到上限，建议上 GPU 云训练）。
4. 若要继续提升 S4 SL 底座，可考虑对局级决策标注（搜索/rollout 给出弃和 vs 强攻价值）而非单步老师标注；或把当前底座当作最终交付版本。

## 5. 本目录文件

- `checkpoints/best_s4_v2.pt`, `checkpoints/latest_s4_v2.pt`：v8 微调权重（13.3 MB each，`tile_centric_s4_v2` / v6 / 1209 维，可用 `policies.S4V2Policy` 直接加载）
- `reports/s4_v2_report.json|md`：训练报告与完整 history
- `train.log`：训练日志
- `evals/01..05_*.summary.json|log`：各次竞技场摘要（leaderboard + pairwise）与日志
- `evals/dagger_r2_defense_sampling.log`：defense_hard DAgger 采数日志
- `evals/ppo_r1_train.log`, `evals/ppo_r2_train.log`、`evals/ppo_r*_eval_curve.json`：PPO 训练日志与 eval 曲线摘要（完整 history 在本地 ignored 的 `outputs/s5_v2_ppo_r*/reports/`）
- `manifest.json`：全部文件大小与 sha256
