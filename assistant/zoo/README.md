# 策略版本库 (`assistant/zoo/`)

每次迭代升级的策略都会单独冻结保存在本目录下的子文件夹中（每个版本自包含 `manifest.json` + 相对导入隔离的 `pkg/`）。

## 为什么要按版本单独保存？

1. **纵向精准对照**：直接把新版本和老版本放进同一张牌桌（同一批随机种子 + 四座轮转），一眼看出每次升级净涨多少分，避免“感觉变强了”。
2. **训练数据与对手池多样性**：后续做监督学习（SL）轨迹采集或强化学习（RL）对手池训练（League / Self-Play）时，可以让不同代际、不同随机度的历史版本混在一起当对手，防止神经网络过拟合到某一个固定习惯。
3. **100% 版本隔离**：主线 `assistant/` 继续往 `v4 / v5 / ...` 迭代时，老版本文件夹里的冻结代码完全不受影响。

---

## 已归档版本档案

| 版本文件夹 | Git Commit | 核心升级点 | 10,000 局大样本记录 |
| :--- | :--- | :--- | :--- |
| `v2_ev_base` | `8cb0cfc` | 初代完整全套 `AssistantPolicy`（`swap_v2 + void_v3 + opponent_read + discard_v2 + tactics`） | `det: +0.204 (±0.086)` / `rand: +0.079 (±0.086)` (`outputs/arena_tournament_large.json`) |
| `v3_goodwait_read` | `3f0bcd9` | 摸切/手牌未变放过牌读牌 + 1向听好型前瞻 + 三家碰提速 + 杠钱追回 + 收紧随机抽样 + 缓存限额 | `rand: +0.130 (±0.080)` / `det: +0.081 (±0.084)`，同桌赢 `v2 +0.077`、显著赢 `s3_plus +0.167*` (`outputs/arena_v2_vs_v3.json`) |
| `v4_waitq_tactics` | `66e601a` | 听对手缺门/边幺/已知换牌必打听口加成 + 按自身番数动态缩放防守 + 中盘 1→2 暗杠追回 + 收紧不降向听缩手碰牌与碰后攻防弃牌 | `det: +0.056 (±0.089)` / `rand: +0.030 (±0.088)`，同桌显著赢 `s3_plus +0.180*`、赢 `v2 +0.144`，与 `v3` 持平互补 (`outputs/arena_v3_vs_v4.json`) |
| `v5_unified_ev` | `0eaef06` | 碰/不碰统一接入 `discard_v2` 同口径 EV + 1向听真实番数与听口双期望 + `Kabe` 绝张壁断搭与早巡切中张读牌（点炮校准 ECE 降至 `0.0013`） | **`det: +0.092 (±0.084)` 全场第 1**，显著赢 `v3_det +0.195*`、大胜 `s3_plus +0.251*`、最低 `di2+ 7.80%`、单局均胡 `+1.673` (`outputs/arena_v4_vs_v5.json`) |
| `v6_human_tactics` | `481df17` | 人类实战精调合集：早巡清缺生张中张顺序 + 普通 4~5 对子果断碰牌 + 听牌换听改良/摸杠潜力 + 四川龙七对精确向听 + 早中盘 10+ 张清一色动态潜力与成势碰 + 断张胡牌确定档反推 + 定缺感知牌墙 IPF 校正 | 320 局配对初测领先 `v5_det +0.153`（胡率 `71.6% vs 70.9%`，清一色翻倍 `6.25% vs 2.97%`），待跑 `v5 vs v6` 10,000 局对照赛 |
| `v7_winchoice` | `dea8390` | 0 番点炮"胡 vs 弃胡搏自摸"同口径 EV + 宽听自摸通道 | 与 v6 同场 6000 局: `det: +0.076`，同桌显著赢 `v6 +0.169*`，坐稳第一 |
| `v8_flush_push` | `c1ac7c1` | **方案A**: 0 向听小胡 vs 1 向听清一色改用线性期望得分（`flush_odds` 标定表 + 高危弃张安全阀） | 16000 局: `det: +0.010`，同桌 `vs v7 −0.103(±0.16)`；清一色率 `8.4%→11.3%`、胡率 `71.1%→68.1%`、重赔 `12.8%→14.0%` → **会做大牌了但净亏** |
| `v9_flush_push_cal` | `c1ac7c1` | v8 的校准版：判据补上「退听后对手先胡」的机会成本 `p×(分+v)`，并加 `P(做成听牌)≥0.5` 地板 | 36000 局: `det: +0.075 (±0.047)`，同桌 `vs v7 +0.009(±0.10)` 不可分、`vs v8 +0.108*`、`vs v6 +0.191*`；清一色率 `9.2%` → **与 v7 完全同级，博大改动零净收益** |

### 36,000 局定标（`outputs/arena_tier_9k.json`，9000 副 × 4 轮转，六策略混合场）

CI 已压到 `±0.047~0.051`，这是目前分辨率最高的一次，梯度边界可以定死：

| 策略 | 场均净分 | ±95%CI | 胡率 | 清一色 | 清一色均分 | 大赢≥6 | 重赔 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v9_flush_push_cal_det` | **+0.075** | 0.047 | 70.6% | 9.2% | 6.27 | 14.9% | 13.4% |
| `v7_winchoice_det` | **+0.066** | 0.048 | 71.1% | 8.5% | 6.24 | 14.8% | 13.0% |
| `v9_flush_push_cal_rand` | +0.034 | 0.051 | 70.7% | 9.2% | — | 15.2% | 13.5% |
| `v7_winchoice_rand` | −0.027 | 0.050 | 70.5% | 8.3% | — | 14.5% | 13.3% |
| `v8_flush_push_det` | −0.051 | 0.050 | 68.2% | 11.6% | 5.65 | 14.7% | 13.9% |
| `v6_human_tactics_det` | −0.099 | 0.047 | 73.6% | 5.2% | 6.21 | 12.2% | 12.5% |

**三条定死的结论**

1. **`v9 − v7 = +0.009 (±0.10)`：完全不可分。** 清一色博大（v8→v9）这条路最终只是把 v8 的亏损补回到 v7 水平，没有创造任何净收益。
2. **`v8 − v6 = +0.018 (±0.11)`：v8 与 v6 同级，同在末档。** 而 v8 清一色率是 v6 的 2.2 倍（`11.6% vs 5.2%`，+6.4pp），净分只差 +0.047 → **大牌率与净分近乎正交**。
3. **`v7 − v6 = +0.218*` 是全场最大可靠差距。** 真正的收益来自 v7 那一代「0 番弃胡搏自摸」的同口径 EV，不是后来的博大。
4. 附带发现：随机化代价不对称——`v7_det − v7_rand = +0.139*`（显著），而 `v9_det − v9_rand = +0.049`（不显著）。v9 的博大分支反而让策略对随机扰动更稳。

零和校验：六策略席位加权均分 `+0.00024`，符合四家零和。

---

## 版本状态（`manifest.json` 的 `status` 字段）

- **现役**：`v2_ev_base` `v3_goodwait_read` `v4_waitq_tactics` `v5_unified_ev` `v7_winchoice` `v9_flush_push_cal`
- **已作废**：`v6_human_tactics`（−0.099，显著弱于 v7 −0.218）、`v8_flush_push`（−0.051，显著弱于 v9 −0.108，与 v6 同级）

作废**不等于删除**：`load_version()` 照常能加载，网页对手池 `top_mix` 里 v6 继续当人类风格对手（风格多样性有价值）；区别只在**默认不再参与样本对局**——锦标赛会直接拒绝并提示：

```bash
$ python tools/run_arena_tournament.py --policies v6_human_tactics_det,v7_winchoice_det --deals 9000
以下策略已标记作废(status=deprecated), 默认不参与样本对局:
  v6_human_tactics_det
确需复现历史对照请加 --allow-deprecated。
```

需要复现历史结论（比如重跑那 36000 局）就加 `--allow-deprecated`。

代码侧读状态：`list_active_versions()` / `list_deprecated_versions()` / `is_deprecated(ver)` / `status_of(ver)`。

> 注：`v2`~`v5` 未作废。它们档案里的分数（如 v5 `+0.092`）来自各自不同的对手场，与这次 36000 局不可横向比较；要判它们该不该弃，得先放进同一场跑一次。

---

## 常用命令

### 1) 以后每次迭代完一键归档新版本

```bash
python -m assistant.zoo.snapshot_tool --name v4_xxx --note "一句话写清本次升级内容"
```

### 2) 锦标赛直接拉任意历史版本同桌混战

支持写法：`<版本名>_det`（确定性）、`<版本名>_rand`（受控随机）、`zoo:<版本名>`：

```bash
# 直接让 v2 和 v3 同桌打 10,000 局 (2500 副牌 x 4 轮转)
python tools/run_arena_tournament.py \
  --policies s3_rule,s3_plus,v2_ev_base_det,v3_goodwait_read_det,v3_goodwait_read_rand \
  --deals 2500 --workers 10 --resume --out outputs/arena_v2_vs_v3.json
```

### 3) 网页人机对战指定任意历史版本当对手

```bash
python -m play.server --ai zoo:v2_ev_base --port 8770
python -m play.server --ai zoo:v3_goodwait_read --port 8770
```

### 4) 后续 SL/RL 代码里一键构建多代对手池

```python
from assistant.zoo import list_versions, load_version, build_opponent_pool

print(list_versions())  # ['v2_ev_base', 'v3_goodwait_read']
pool = build_opponent_pool(include_deterministic=True, include_stochastic=True)
```
