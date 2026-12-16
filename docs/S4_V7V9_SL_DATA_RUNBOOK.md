# S4 v2 数据生成与训练执行手册（Assistant + v7/v9 + encoder.v5）

本手册是当前唯一的 SL 采数与 S4 v2 训练操作指南，配套规格见 `strategy_S4_supervised_spec.md` 与 `strategy_S5_rl_spec.md`。

## 1. 数据设计原则

1. **决策纯度优先（2 Teacher + 2 Opponent 混编）**
   - 每局随机分配 **2 个导师座位 + 2 个陪练对手座位**（四方位庄闲均衡轮换）。
   - 只记录导师座位的决策、单局最终结算分（`final_scores`，用于预热 `ValueHead`）与上帝视角 Belief 标签（`labels`，用于辅助头监督）。
2. **默认阵容（已固化在 `tools/generate_zoo_sl_data.py`）**
   - 导师池：`v7_winchoice_det`（50%）+ `v9_flush_push_cal_det`（50%）。
   - 陪练池：`v7_winchoice_rand`、`v9_flush_push_cal_rand`、`v11_astra_rand`、`v6_human_tactics_rand`、`v5_unified_ev_rand`、`v3_goodwait_read_rand`、`s3_plus`。
3. **原始协议与特征版本解耦**
   - 落盘为 `s2.v4` 原始协议 `.jsonl.gz` 分片，不含编码向量；未来算牌器或特征编码升级时，同一批棋谱可直接复用，无需重跑 30,000 局。

## 2. Step 1：8 局采数冒烟自检

```bash
python tools/generate_zoo_sl_data.py \
  --games 8 \
  --shard-games 4 \
  --workers 4 \
  --seed-start 700000 \
  --out-dir outputs/s4_v7v9_smoke
```

## 3. Step 2：30,000 局全量采数（约 150 万~230 万条样本）

```bash
python tools/generate_zoo_sl_data.py \
  --games 30000 \
  --shard-games 500 \
  --seed-start 700000 \
  --out-dir outputs/s4_v7v9_zoo_data \
  --resume
```

中断后重新运行同一命令即可通过 `--resume` 自动续跑未完成分片。

## 4. Step 3：训练 S4 v2 单主干多任务底座（`tools/train_s4_v2.py`）

先用 8 局冒烟数据验证端到端训练链路：

```bash
python tools/train_s4_v2.py \
  --data-dir outputs/s4_v7v9_smoke/shards \
  --manifest outputs/s4_v7v9_smoke/manifest.json \
  --output-dir cloud_outputs/s4_v2_smoke \
  --encoder-version v5 \
  --profile-mode clean \
  --epochs 2 \
  --eval-samples 200 \
  --pipeline stream
```

正式全量训练（512×6 Pre-LN ResNet + Policy/Value/AuxBelief 三头 + AdamW + Warmup Cosine LR）：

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

产出：
- `cloud_outputs/s4_v2_v7v9/checkpoints/best_s4_v2.pt`（按验证集 `non_forced_accuracy` 选优，含 `PolicyHead` + `ValueHead` + `AuxBeliefHead`）
- `cloud_outputs/s4_v2_v7v9/reports/s4_v2_report.md`

如需实景 OCR 抗噪分支，从 `best_s4_v2.pt` 轻量微调即可：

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

## 5. Step 4：衔接 S5 v2 PPO

验证 `best_s4_v2.pt` 在千局对战中逼近 `v7/v9` 后，直接加载其 `PolicyHead` 与预热好的 `ValueHead`，按 `strategy_S5_rl_spec.md` 启动 S5 v2 PPO 自我博弈强化学习。
