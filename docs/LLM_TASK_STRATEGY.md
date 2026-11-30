# 任务书：为四川麻将决策辅助器交付一个「独有改进版本」

> 版本号 `v11_<你的标识>`。读完本文你应该能直接开工，不需要再问背景。

---

## 0. 一句话

仓库里有一套已经打到相当水平的四川麻将（血战到底）决策程序。**你要在不改变规则、不改变评测工具的前提下，改出一版比现有版本更强的策略，交成一个独立版本目录，并附上「改了什么、为什么这么改、怎么验证的」。**

我们会把各家的版本匿名混战，看谁真的改对了。

---

## 1. 你会拿到什么

| 内容 | 说明 |
|---|---|
| 完整代码仓库 | `assistant/` 是策略本体，`play/` 是规则引擎与对战平台，`tools/` 是评测工具 |
| 参考对局数据 | `data/llm_ref/reference_deals_2000.json.gz`（2000 副 / 8000 局，200 KB，已入库）。解压：`gunzip -k data/llm_ref/reference_deals_2000.json.gz` |
| 冻结/评测工具 | `assistant/zoo/snapshot_tool.py`、`tools/shadow_diff_versions.py`、`tools/run_arena_tournament.py` |

**运行环境**：Python 3.11+，仓库根目录执行，命令前加 `PYTHONPATH=.`。
Windows 用 `.venv/Scripts/python.exe`，Linux/macOS 用 `python`（下文统一写 `python`）。

---

## 2. 规则概要

> **规则以 `play/` 的代码实现为唯一准绳。** 本文与代码冲突时以代码为准。

- 108 张牌：万 / 条 / 筒各 36 张，无字牌、无花牌。
- 四人，每人 13 张起手，庄家 14 张。
- **定缺**：开局每人指定一门作为「缺门」，必须先打完缺门牌才能胡。
- **换三张**：开局每人选 3 张同花色的牌与对家交换（方向由骰子定）。
- **血战到底**：一家胡牌后其余人继续打，直到三家胡牌或牌墙摸完。
- **查叫**：牌墙摸完仍有未听牌者，未听者按听牌者的番数赔付（俗称「查大叫」）。
- **番型**：平胡 0 番、对对胡 1 番、七对 2 番、龙七对 3 番、清一色 2 番、金钩钓（必与对对胡复合）2 番，每「根」（四张同牌 / 杠）加 1 番。
- **计分**：`2 ^ 番`，即 0/1/2/3 番 = 1/2/4/8 分，**3 番封顶**。
- 自摸三家各付，点炮一家付。

**注意 3 番封顶的分量**：清一色（2 番 = 4 分）与平胡带一根（1 番 = 2 分）只差 2 分，但清一色要牺牲听牌速度。这个赔率关系决定了「博大牌」在这套规则里到底值不值——**这是你要自己判断的事，不要靠直觉**。

---

## 3. 代码地图

### 策略本体 `assistant/`

| 模块 | 职责 | 主要入口 |
|---|---|---|
| `bot.py` | 总调度，把各模块串成一次决策 | `AssistantPolicy` |
| `swap_v2.py` | **换三张**选牌 + 定缺 v2 | `choose_swap_v2`、`choose_void_v2` |
| `void_v3.py` | **定缺** v3（含蒙特卡洛采样版） | `choose_void_v3`、`sample_void_v3` |
| `discard_v2.py` | **出牌**评估，全套 EV 计算的核心 | `score_discard_candidates_v2`、`evaluate_hand_ev_state` |
| `tactics.py` | **碰 / 杠 / 胡 or 弃胡** 的战术判断 | `advise_pong`、`advise_kong`、`win_or_pass_ev`、`analyze_endgame_chajiao` |
| `opponent_read.py` | 读对手手牌、估算点炮概率 | `read_opponent`、`estimate_dealin_prob` |
| `opp_waits.py` | 反推对手听口 | `opponent_wait_tables` |
| `counting.py` | 张数统计、剩余牌估计、送牌率标定 | — |
| `danger.py` | 危险牌分析 | `analyze_danger` |
| `own_hand.py` | 自身向听、进张、听口质量 | — |
| `tiles.py` / `state.py` | 牌与状态的底层数据结构 | — |
| `flush_odds.py` | 清一色做成听牌的概率标定表 | `p_flush_tenpai` |

### 规则引擎与对战 `play/`
`engine`（规则）、`session`（一局流程与结算）、`server`（本地网页对战）、`static/index.html`（前端）。

**这部分你不要改。** 改了就是改规则。

### 工具 `tools/`
`run_arena_tournament.py`（多人混合对局）、`shadow_diff_versions.py`（影子测，见 6.3）、`build_blind_pack.py` / `analyze_blind_pack.py`（盲测包，主办方用）。

**这部分你不要改。** 改了就是改考卷。

### 版本库 `assistant/zoo/`
每个子目录是一个冻结版本，自包含 `pkg/`（策略代码快照）+ `manifest.json`。参赛单位就是这里的目录。

---

## 4. 当前水平（基线）

最近一次定标：9000 副 × 4 座轮转 = 36000 场，六策略混合场，置信区间 ±0.047。

| 版本 | 场均净分 | 胡率 | 自摸率 | 清一色率 | 清一色均分 | 重赔率 | 平均胡分 |
|---|---|---|---|---|---|---|---|
| **v9**（现役） | +0.075 | 70.6% | 29.2% | 9.2% | 6.27 | 13.4% | 2.18 |
| **v7**（现役） | +0.066 | 71.1% | 29.2% | 8.5% | 6.24 | 13.0% | 2.11 |
| **v10**（主线） | 未测 | — | — | — | — | — | — |

几点说明：

- 四家零和，六个策略均值加起来是 0，所以「净分」是相对对手池的**相对水平**，不是绝对盈利能力。
- **单局分数标准差 5.4**，一副牌（4 局轮转）配对差标准差约 3.0。这意味着：**400 副只能分辨 0.26 分以上的差距**，别拿小样本下强弱结论。
- 每副（4 局轮转）约 **620 次决策**：出牌 44 次、过牌 97 次、碰 3 次、换三张 4 次、定缺 4 次、杠 1 次。

---

## 5. 已封档的方向（省你时间，不是禁止）

以下方向已经被 36000 局验证过，写进版本档案并标记作废。**你可以挑战，但必须拿出比 36000 局更强的证据。**

| 版本 | 内容 | 实测结果 | 结论 |
|---|---|---|---|
| `v6_human_tactics` | 人类实战精调合集（序盘、对子碰、换听、龙七对） | −0.099（±0.047），显著弱于 v7 | 已被 v7 超越 |
| `v8_flush_push` | 为清一色退 1 向听（线性期望得分判据） | −0.051，清一色率 +6.4pp 但净分不涨 | **提高大牌率不带来收益** |

更细的一条：`v7 → v9` 只改清一色博大的判据，清一色率从 8.5% 到 9.2%，净分差 **+0.009（±0.10）**，完全打平。**想靠调「博大牌」的旋钮涨分，历史数据说这条路已经走到头。**

**这不代表「大牌」这条路彻底死了**——它只说明「在听牌与清一色之间二选一」这个具体判据无效。有没有别的路子，你自己判断。

---

## 6. 你的任务

### 6.1 隔离规则（先读这条，违反直接取消资格）

**仓库主线的 `assistant/` 是只读的。你一行都不能改。**

原因很直接：会有多个模型同时做这份题。如果大家都去改同一份 `assistant/`，就会互相覆盖；而且冻结出来的版本会混进别人的改动，最后谁也说不清是谁改的。

**正确做法：建一个你自己的目录，把源码复制进去，只改那份副本。**

```bash
# 1) 复制运行时源码到你的独立目录（<你的标识> 换成你的名字，如 gpt / claude / qwen）
mkdir -p contenders/<你的标识>/assistant/adapters
cp assistant/*.py contenders/<你的标识>/assistant/
cp assistant/adapters/*.py contenders/<你的标识>/assistant/adapters/

# 2) 之后所有修改都在 contenders/<你的标识>/assistant/ 里做
#    仓库主线的 assistant/ 从此不再被触碰

# 3) 冻结时明确告诉工具：从你的目录读，不要读主线
PYTHONPATH=. python -m assistant.zoo.snapshot_tool \
  --name v11_<你的标识> \
  --src-dir contenders/<你的标识>/assistant \
  --note "一句话说明改了什么"
```

冻结工具会打印 `源码来源: contenders/... (仓库主线 assistant/ 未被读取)`，看到这行才算对。

**如果你是在自己的仓库副本里工作**（推荐，物理隔离最彻底），那就跳过 `contenders/`，直接在你的副本里改 `assistant/`，冻结时不用 `--src-dir`。但交回来的**只有 `assistant/zoo/v11_<你的标识>/` 这一个目录**，`assistant/*.py` 的改动一律不合并。

**三种交付一律退回：**

1. 改了主线 `assistant/*.py`（哪怕只是加注释）。
2. `pkg/` 里残留 `from assistant.xxx import`（会在运行时悄悄用主线代码，你的版本就变成"主线的影子"）。
3. 交了一个依赖别家版本的目录。

第 2 条有自动检查，别心存侥幸：

```bash
PYTHONPATH=. python tools/check_contender.py assistant/zoo/v11_<你的标识>
```

它会静态扫三种写法（`from assistant.x import` / `import assistant.x` / `from assistant import x`），再在独立子进程里加载你的版本，核对 20 个模块是不是都从你自己目录里读的。**七项全 PASS 才算交付完成。**

### 6.2 改哪里

只改 `contenders/<你的标识>/assistant/*.py` 里的**决策逻辑**。优先级由你定，但下面几个位置目前**没有被单独验证过**，属于空白区：

- **换三张**（`swap_v2.choose_swap_v2`）：每副只有 4 次决策，但决定整副牌的结构。历次大样本实验里从未单独测过它的改动。
- **定缺**（`void_v3.choose_void_v3`）：每副 1 次，影响全局。同样没被单独测过。
- **过 / 碰 / 杠**（`tactics.py`）：占决策数 60% 以上，但历史上只做过整体替换，没做过细粒度改动。

**不建议**的方向：继续微调 `discard_v2` 里已有权重（`w_*` 参数）。这些参数已被人反复调过，边际收益极低，且改动容易被大样本噪声吞掉。

### 6.3 交付物

交三样，缺一不可：

**① 版本目录** `assistant/zoo/v11_<你的标识>/`

必须用工具冻结，**不要手工 `cp`**（历史上有版本因为 `cp` 漏了模块直接加载失败）：

```bash
PYTHONPATH=. python -m assistant.zoo.snapshot_tool \
  --name v11_<你的标识> \
  --src-dir contenders/<你的标识>/assistant \
  --note "一句话说明改了什么"
```

如果你在自己的仓库副本里工作，去掉 `--src-dir` 即可。

冻结后 `assistant/zoo/v11_<你的标识>/pkg/` 就是自包含快照——**它复制了 18 个运行时模块，并把你新增的辅助模块一并收进来（沿 import 自动求依赖闭包），所以它不依赖主线，也不依赖别人**。

验证它能加载、能参赛，并且隔离干净：

```bash
# 准入自检（七项必须全 PASS）
PYTHONPATH=. python tools/check_contender.py assistant/zoo/v11_<你的标识>

PYTHONPATH=. python tools/run_arena_tournament.py \
  --policies v11_<你的标识>_det,v7_winchoice_det,v9_flush_push_cal_det \
  --deals 4 --workers 2 --no-s4 --out outputs/_smoke_<你的标识>.json
```

**② 改动说明** `assistant/zoo/v11_<你的标识>/CHANGELOG.md`

```markdown
# v11_<标识>

## 一句话
（改了什么，一句话说清）

## 改了哪些判断
| 文件 | 函数 | 原来怎么判 | 现在怎么判 | 依据 |
|---|---|---|---|---|

## 依据
（说清你是从哪批数据、哪些局看出问题的。给 seed 或局号，别写"我觉得"）

## 预期影响
（你预计哪个机制指标会动、动多少、为什么）

## 自检结果
（影子测触发率、自测的指标方向，见下）
```

**③ 自检报告**：写在 CHANGELOG 的「自检结果」里，含两项数据：

```bash
# a) 影子测：你的改动实际改变了多少决策
PYTHONPATH=. python tools/shadow_diff_versions.py \
  --base v9_flush_push_cal --cand v11_<你的标识> \
  --deals 400 --out outputs/shadow_v11_<你的标识>.json
```

报告里要写：**总分歧率**、**按决策类型（discard / pass / pong / swap / void / win）的分歧率**。
判定标准：**总分歧率 < 1% 视为「改动没落地」**，直接退回。

```bash
# b) 自测：300 副，看机制指标方向是否符合预期
PYTHONPATH=. python tools/run_arena_tournament.py \
  --policies v11_<你的标识>_det,v7_winchoice_det,v9_flush_push_cal_det \
  --deals 300 --workers 8 --no-s4 --out outputs/selftest_<你的标识>.json
```

300 副**不足以**证明你更强（只能分辨 0.3 以上的差距）。这一步的目的是**确认你改的机制真的动了**，不是证明净分提升。

---

## 7. 我们会怎么判

### 第一关：准入（机器自动）

| 检查项 | 怎么查 | 不过怎么办 |
|---|---|---|
| 版本可加载、能参赛 | `check_contender.py`「隔离加载」 | 退回 |
| **完全自包含，不引用主线** | `check_contender.py`「静态隔离」「相对导入完整性」 | 取消资格 |
| 交付物完整（manifest / pkg / CHANGELOG） | `check_contender.py` | 退回 |
| 影子测总分歧率 | **≥ 1%** | 退回，改动没落地 |
| 未改动主线、工具、他人版本 | `check_contender.py --git-clean-check` | 取消资格 |

### 第二关：粗筛（约 800 副，混合场）

所有过准入的版本同场混战，看**机制指标**是否与你自述的「预期影响」一致。

### 第三关：精测

粗筛胜出者进大样本（约 20000 副），用**盲测包**判定——你不被告知包内是哪个版本、对手是谁。

### 判定标准（这条最重要）

**不看「谁净分高」，看「机制指标是否同向且显著」。**

原因有实测数据支撑：真差距 0.22 时，400 副的净分只有 **28.7%** 概率能看出来；但「自摸率」「平均胡分」这类中间量，同一样本下 **99.8%** 能看出来。净分是最吵的指标，它只是最后用来确认方向的。

所以你的 CHANGELOG 里「预期影响」写什么，我们就在精测里核什么：

- 你说「降低了点炮」，那就看重赔率降没降。
- 你说「提高了听牌速度」，那就看胡率、平均巡数。
- **说不出预期影响的改动，等于没法验证的改动。**

一个反例（不合格）：

> 我优化了评分函数，引入更精细的权重，整体表现应当有提升。

问题：没有具体判断、没有预期指标、无法核对。这种交付直接退回。

一个正例（合格）：

> 改 `tactics.advise_pong`：当自己 1 向听且对子只有 2 个时，原来不看牌墙余量一律不碰；现在若该对子在牌墙剩余 ≥2 张且碰后能进 0 向听，则碰。
> 依据：参考数据中 seed 120000~121200 段，我有 37 副因此少了一次提速。
> 预期：胡率 +0.5~1pp，平均巡数 −0.2；重赔率可能 +0.3pp。
> 自检：影子测总分歧 2.1%（pong 类 18%，其余 0）。

---

## 8. 禁止事项

1. **不改主线**：仓库的 `assistant/*.py` 是只读的，只在 `contenders/<你的标识>/` 或自己的仓库副本里改。改了主线的版本一律取消资格。
2. **不改规则**：`play/` 一行都不能动。
3. **不改评测工具**：`tools/` 一行都不能动。
4. **不改其他版本**：`assistant/zoo/` 里除你新建的目录外，其他一律不动。
5. **不引用主线代码**：`pkg/` 里出现 `from assistant.x import` 等于你的版本是"主线的影子"，取消资格。
6. **不用小样本下结论**：400 副以下不许在 CHANGELOG 里写「显著提升」。
7. **不猜考试牌**：精测用的牌局由主办方用未公开的 seed 生成，你无从获知；即便你跑了大量 seed 做自测，也请在 CHANGELOG 里如实写明用了哪些。
8. **不交「只改注释/只重命名」的版本**：影子测会把它打成 0% 分歧。

---

## 9. 命令速查

```bash
# 建独立工作目录（不碰主线）
mkdir -p contenders/xxx/assistant/adapters
cp assistant/*.py contenders/xxx/assistant/
cp assistant/adapters/*.py contenders/xxx/assistant/adapters/

# 冻结（从你的目录读，主线不被读取）
PYTHONPATH=. python -m assistant.zoo.snapshot_tool --name v11_xxx --src-dir contenders/xxx/assistant --note "说明"

# 准入自检（七项全 PASS 才交）
PYTHONPATH=. python tools/check_contender.py assistant/zoo/v11_xxx

# 影子测（改动触发率）
PYTHONPATH=. python tools/shadow_diff_versions.py --base v9_flush_push_cal --cand v11_xxx --deals 400

# 小规模对局
PYTHONPATH=. python tools/run_arena_tournament.py --policies v11_xxx_det,v7_winchoice_det,v9_flush_push_cal_det --deals 300 --workers 8 --no-s4 --out outputs/selftest.json

# 加载某个版本（确认能跑）
PYTHONPATH=. python -c "from assistant.zoo import load_version; print(load_version('v11_xxx', stochastic=False).__class__)"

# 本地网页人机对战（可选，自己上桌打）
PYTHONPATH=. python -m play.server --ai top_mix --no-browser
```

参考数据的结构：`{"games": [{"seed", "dealer", "lineup", "seats": [{"policy", "score", "won", "self_draw", "dealt_in", "blowup", "big_win", "flush", "unready_end", "kongs"}]}]}`。
一副牌对应 4 个 `game`（4 个座位排列），`seed` 相同。你要按 `seed` 聚合成「副」，否则会把同一副牌算成 4 次独立样本。

`score` 是该局净分（3 番封顶，2^番 计分）。`blowup` 指放炮给大牌（≥2 番）。

---

## 10. 一句话总结

**在你的独立目录里改（主线一行不动）、改动必须落地（触发率 ≥1%）、必须可核对（有预期指标）、必须可复现（说明用了哪些牌）。**

三条硬门槛：

| 门槛 | 命令 | 不过的后果 |
|---|---|---|
| 主线未被改动 | `git status --short assistant/*.py` 应为空 | 取消资格 |
| 版本完全自包含 | `check_contender.py` 七项全 PASS | 取消资格 |
| 改动真的落地 | 影子测分歧率 ≥ 1% | 退回 |

做不到这三条，改得再多也是白改——历史上改 244 行只影响千分之二决策的版本，就是这么被退回的。
