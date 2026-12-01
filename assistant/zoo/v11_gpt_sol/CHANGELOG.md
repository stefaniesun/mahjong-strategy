# v11_gpt_sol

## 一句话
对未听牌出牌候选，用公共信息估算的墙内有效进张和流局前命中率修正牌面进张 EV，减少把对手暗手中的牌误判为可兑现进张。

## 改了什么

仅改变未听牌出牌候选的进张估值，不调整规则、换三张、定缺或基础向听算法。

## 改了哪些判断

| 文件 | 函数 | 原来怎么判 | 现在怎么判 | 依据 |
|---|---|---|---|---|
| `pkg/discard_v2.py` | `score_discard_candidates_v2` | 未听牌时进张收益为 `w_live_log * log1p(live)`，其中 `live` 由牌面未见张数累计；墙内期望只用于候选展示。 | 使用 `wall_expected_live * total_unseen / wall_count` 折回与 `live` 同量级并以 `live` 封顶，再加 `1.20 * p_before_end` 比较本局流局前摸到进张的机会；缺少墙内估计时退回旧 `live`。向听与缺门约束不变。 | `own_hand.py` 已逐候选计算墙内进张与超几何命中率，旧评分没有消费这两项；影子牌副有实际决策差异。 |

仅修改 `contenders/gpt_sol/assistant/discard_v2.py`，由冻结工具打包至 `pkg/`；未修改主线 `assistant/*.py`、规则或评测工具。`tactics.advise_pong` 调用同一 EV 函数，因而有间接分歧。

## 依据

- 代码口径：`own_hand.py` 对候选的 `wall_expected_live` 从公共可见信息与已胡者/换牌约束估计墙内张数，并计算 `p_before_end`；`discard_v2.py` 原未听牌分支只消费 `live`。新判据没有读取真实牌墙或对手暗手。
- 影子数据：工具默认 seed **900000–900399**，基线 `v9_flush_push_cal` 推进 400 副；例子：seed 900002 座位 1 原打 3 万、候选打 1 条，seed 900004 座位 1 原打 5 筒、候选打 1 筒；具体对照见 `outputs/shadow_v11_gpt_sol.json`。这只是触发证据，并非逐例优劣证明。
- 自测 seed **120000–120299**，300 副、每副 4 座轮转，三策略混合桌（同名策略可重复入桌）。`data/llm_ref/reference_deals_2000.json.gz` 未用于拟合；未获取或猜测盲测牌。

## 预期影响

- 方向假设：对手暗手压住部分牌面进张时，减少依赖虚进张的弃牌；`discard` 分歧率约 5%，部分碰牌边界随 EV 改变。理想情况下流局前进入听牌的机会增加、胡率约 +0.5～1 个百分点、无叫流局率下降。此为待验证假设，不宣称已实现。
- 风险：`p_before_end` 的加分可能诱导为争取更高短期进张而退向听，或造成更多清一色追逐；须在大样本核查胡率、清一色率、点炮/重赔率及净分。

## 自检结果

- 冻结来源：`contenders/gpt_sol/assistant`；冻结工具明确输出“仓库主线 assistant/ 未被读取”。
- 影子测：400 副、**62101** 次决策，**总分歧 952/62101 = 1.53%**（超过 1% 准入阈值）。按基线动作：`discard` **926/17573 = 5.27%**；`pass` **18/38662 = 0.05%**；`pong` **8/1181 = 0.68%**；`swap_three` **0/1600**；`declare_void` **0/1600**；`win` **0/660**（`self_win` 0/474）；`kong` 0/350。动作转移：926 次出牌换牌、18 次过改碰、8 次碰改过。
- 冒烟：4 副、16 局，异常局 0（该次为首轮候选，仅确认加载与对局能力）。
- 最终快照自测：300 副、1200 局，异常局 **0**。候选参战 **1712** 人次：场均净分 **+0.004 ±0.165 (95% CI)**、胡率 **67.4%**、自摸率 **29.1%**、场均点炮 **0.425**、清一色率 **12.6%**、重赔率 **17.1%**。同场 v9（1536 人次）：净分 **+0.127 ±0.159**、胡率 **71.7%**、自摸率 **30.9%**、场均点炮 **0.393**、清一色率 **8.5%**、重赔率 **14.2%**。双方同桌净胜分候选对 v9 为 **−0.181 ±0.37**，不能据此判断净分强弱；但胡率下降、点炮/重赔上升，**不符合预期方向，目前不应宣称策略更强**。工具未输出平均巡数/无叫流局率的完整分层对照，此处不作推断。
- 中途曾尝试仅对最优向听加命中率（总分歧 0.52%），以及对听牌增加命中率（0.67%），均未通过 1% 门槛，均未作为交付版本；首轮弱修正总分歧 0.30%、强化后 0.77% 也未交付。

复现命令（仓库根目录，Windows 可用 `.venv/Scripts/python.exe` 替换 `python`）：

```bash
PYTHONPATH=. python tools/check_contender.py assistant/zoo/v11_gpt_sol --git-clean-check
PYTHONPATH=. python tools/shadow_diff_versions.py --base v9_flush_push_cal --cand v11_gpt_sol --deals 400 --out outputs/shadow_v11_gpt_sol.json
PYTHONPATH=. python tools/run_arena_tournament.py --policies v11_gpt_sol_det,v7_winchoice_det,v9_flush_push_cal_det --deals 300 --workers 8 --no-s4 --out outputs/selftest_gpt_sol.json
```
