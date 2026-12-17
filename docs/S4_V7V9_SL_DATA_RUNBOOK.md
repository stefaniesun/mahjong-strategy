# S4 v2 数据生成、防守特征升级（v6）与 DAgger 纠错手册

本手册记录当前 S4 v2 监督学习底座的完整采数、训练、缓存加速与 DAgger 纠错流程。

## 1. 特征版本升级：`s2.v4.encoder.v6`（1209 维）

在 `encoder.v5`（1090 维，算牌器余牌/赢家 DP/IPF 牌墙/换三张/残局听牌）基础上，新增 **119 维中盘防守与对手威胁特征**：
- **`tile_defense_features`（83 维）**：27 张牌是否对全部在场对手 100% 安全、27 张牌最大单家校准点炮率（现物/双筋/Kabe壁/清一色/过胡）、27 张牌联合多响风险 `1 - prod(1 - p_i)`（直击重赔）。
- **`opponent_threat_features`（36 维）**：三家对手各自的在场状态、听牌概率 `tenpai_prob`、已知手握缺门牌、三门清一色威胁、碰碰胡预警、早巡切中张预警、副露数、杠数、连续摸切数及在场对手比例。

## 2. Step 1：30,000 局基础 SL 数据（已完成可直接复用）

原始分片存的是 `s2.v4` 协议状态，切换 `v5 -> v6` **无需重跑 30,000 局**：

```bash
python tools/generate_zoo_sl_data.py \
  --games 30000 \
  --shard-games 500 \
  --seed-start 700000 \
  --out-dir outputs/s4_v7v9_zoo_data \
  --resume
```

## 3. Step 2：用当前 `s4_v2` 跑 10,000 局 DAgger（单一 `v7_winchoice_det` 纠错）

让当前 `s4_v2` 上桌对抗 `v7/v9/v11`，由 `v7_winchoice_det` 在学生真实走偏的局面上给出唯一标准答案：

```bash
python tools/generate_s4v2_dagger_data.py \
  --student-ckpt <当前best_s4_v2.pt路径> \
  --teacher v7_winchoice_det \
  --opponents v7_winchoice_det,v9_flush_push_cal_det,v11_astra_det \
  --games 10000 \
  --shard-games 500 \
  --seed-start 900000 \
  --out-dir outputs/s4_v2_dagger_r1 \
  --resume
```

## 4. Step 3：用 `encoder.v6` + `--reuse-cache` 混合重训 S4 v2（大幅提速）

加上 `--reuse-cache` 后，第 1 轮完成分片编码落盘，后续 14 轮直接复用缓存，15 轮总耗时从 ~10.7 小时压缩到 ~1 小时：

```bash
python tools/train_s4_v2.py \
  --arch tile_centric \
  --data-dir outputs/s4_v7v9_zoo_data/shards \
  --manifest outputs/s4_v7v9_zoo_data/manifest.json \
  --extra-data-dir outputs/s4_v2_dagger_r1 \
  --output-dir cloud_outputs/s4_v2_tile_v6_dagger \
  --cache-dir /tmp/s4_v2_v6_cache \
  --encoder-version v6 \
  --profile-mode clean \
  --d-model 256 \
  --conv-blocks 3 \
  --transformer-layers 3 \
  --num-heads 8 \
  --epochs 15 \
  --device auto \
  --pipeline cached \
  --reuse-cache
```

如需保留缓存以便后续调参秒开复训，额外加上 `--keep-cache`。

## 5. Step 4：竞技场复测与 S5 v2 准入

用同样 600 副牌 × 4 座轮转（2,400 场）对比 `v7/v9/v11`，重点观察：
- 场均点炮是否从 `0.467` 压回 `~0.40` 区间；
- 重赔率是否从 `16.1%` 压回 `~10~12%`；
- 场均净分逼近 `v7/v9` 后，再加载 `best_s4_v2.pt` 的 Policy + Value 双头进入 S5 v2 PPO。
