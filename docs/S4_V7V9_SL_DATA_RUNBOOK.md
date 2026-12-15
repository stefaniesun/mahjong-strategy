# S4 v7/v9 监督学习（SL）数据生成与训练任务手册

本手册记录使用 Tier-1 规则策略（`v7_winchoice_det`、`v9_flush_push_cal_det`）配合跨代多样化对手池生成高质量监督学习棋谱，并基于新版 `s2.v4.encoder.v5`（1090 维，含算牌器推理特征）重训 S4 底座模型的完整执行步骤。

## 1. 数据设计原则

1. **决策纯度优先（2 Teacher + 2 Opponent 混编）**
   - 每局随机分配 **2 个导师座位 + 2 个陪练对手座位**（四方位庄闲均衡轮换）。
   - **只记录导师座位的决策**与真实上帝视角 Belief 标签（`generate_belief_labels`），绝不把弱对手的次优动作污染进监督标签。
2. **牌局真实性与风格多样性**
   - 默认导师池：`v7_winchoice_det`（50%）+ `v9_flush_push_cal_det`（50%），均走确定性最优分支（`det`）。
   - 默认陪练池：`v7_winchoice_rand`、`v9_flush_push_cal_rand`、`v11_astra_rand`、`v6_human_tactics_rand`、`v5_unified_ev_rand`、`v3_goodwait_read_rand`、`s3_plus`，覆盖做大牌、快碰抢胡、中早期读牌及旧版启发式风格。
3. **原始协议与特征版本解耦**
   - `tools/generate_zoo_sl_data.py` 输出原始 `s2.v4` 协议状态分片（`shards/part_*.jsonl.gz` + `manifest.json`），不包含编码后的特征向量。
   - 同一份棋谱分片既可用于 `s2.v4.encoder.v4`（893 维），也可直接用于 `s2.v4.encoder.v5`（1090 维），无需重复采数。

## 2. Step 1：8 局冒烟自检

在正式跑全量数据前，先用 8 局验证多进程 worker、分片写入、零和校验与合法动作掩码是否全部正常：

```bash
python tools/generate_zoo_sl_data.py \
  --games 8 \
  --shard-games 4 \
  --workers 4 \
  --seed-start 700000 \
  --out-dir outputs/s4_v7v9_smoke \
  --teachers v7_winchoice_det,v9_flush_push_cal_det \
  --opponents v7_winchoice_rand,v9_flush_push_cal_rand,v11_astra_rand,v6_human_tactics_rand,v5_unified_ev_rand,v3_goodwait_read_rand,s3_plus
```

验收检查：
- `outputs/s4_v7v9_smoke/manifest.json` 正常生成，`schema` 为 `"s2.v4"`，`games == 8`。
- `outputs/s4_v7v9_smoke/shards/` 下生成 `part_000000_000004.jsonl.gz` 与 `part_000004_000008.jsonl.gz`。

## 3. Step 2：30,000 局全量采数（约 150 万条样本）

确认冒烟通过后，启动全量采数（`tools/generate_zoo_sl_data.py` 默认已配置为 `v7`/`v9` 导师池与 `seed_start=700000`，避免与历史 `600000` 区间撞局）：

```bash
python tools/generate_zoo_sl_data.py \
  --games 30000 \
  --shard-games 500 \
  --seed-start 700000 \
  --out-dir outputs/s4_v7v9_zoo_data \
  --resume
```

说明：
- 每 500 局落盘 1 个分片，共 60 个分片（`shards/part_*.jsonl.gz`）。
- 若中途被中断，直接重新执行同一命令即可通过 `--resume` 跳过已完成且校验通过的分片继续跑。
- 可选扩展：如需把当前主线最新优化的 `assistant/` DP/IPF 算牌器策略也作为导师之一，可先用 `python -m assistant.zoo.snapshot_tool` 快照新版本，再通过 `--teachers` 显式加入。

## 4. Step 3：使用 `s2.v4.encoder.v5`（1090 维）训练新版 S4

`learning/datasets/dataset_builder.py` 与 `tools/cloud_train_s4_50k_cached.py` 已支持 `--encoder-version v5`（对应 `s2.v4.encoder.v5`，1090 维，包含胜率/大牌推断、IPF 牌墙期望、残局精确听牌与换三张锁定下界特征）。

先用冒烟数据快速验证训练管线端到端打通：

```bash
python tools/cloud_train_s4_50k_cached.py \
  --data-dir outputs/s4_v7v9_smoke/shards \
  --manifest outputs/s4_v7v9_smoke/manifest.json \
  --output-dir cloud_outputs/s4_v7v9_v5_smoke \
  --encoder-version v5 \
  --belief-epochs 1 \
  --policy-epochs 1 \
  --eval-samples 200 \
  --pipeline stream
```

全量训练命令：

```bash
python tools/cloud_train_s4_50k_cached.py \
  --data-dir outputs/s4_v7v9_zoo_data/shards \
  --manifest outputs/s4_v7v9_zoo_data/manifest.json \
  --output-dir cloud_outputs/s4_v7v9_v5 \
  --encoder-version v5 \
  --belief-epochs 3 \
  --policy-epochs 5 \
  --device auto \
  --pipeline cached
```

训练完成后产出：
- `cloud_outputs/s4_v7v9_v5/checkpoints/belief_s4.pt`（含 `"encoder_version": "s2.v4.encoder.v5"`）
- `cloud_outputs/s4_v7v9_v5/checkpoints/policy_s4.pt`（含 `"encoder_version": "s2.v4.encoder.v5"`）
- `cloud_outputs/s4_v7v9_v5/reports/s4_training_report.md`

## 5. Step 4：衔接 S5 PPO 强化学习

以新产出的 `belief_s4.pt` 与 `policy_s4.pt` 作为 S5 PPO 的初始化底座继续做自我博弈强化学习微调。由于 checkpoint 已记录 `"encoder_version": "s2.v4.encoder.v5"`，后续加载和评估时需保持特征维度一致（1090 维）。
