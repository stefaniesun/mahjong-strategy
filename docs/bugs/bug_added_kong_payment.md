# BUG：碰后摸到第四张立即杠（明杠）未收杠钱，被误按“补杠 = 0 分”结算

- **状态**：已修复（Python 与 Rust 0.3.0）
- **记录日期**：2026-12-22
- **严重级别**：中高（奖励/结算函数错误，直接影响策略学习目标与对局得分）
- **影响面**：`engine/` 结算、对局界面、rule 策略、RL 奖励、竞技场统计、既有规则的测试/文档
- **复现牌局**：`outputs/play/20261222_191721/hand001_seed275883247.json`（本地运行产物，已被 `.gitignore` 忽略；关键步骤见下）

## 修复说明

保持 `added` 动作和索引不变，宣告时判断是否刚摸到第四张，确认无人抢杠后才按 R7 记账。历史动作回放会按当前规则重新结算。训练和评测需重新构建 Rust 扩展，旧分数与新规则下的结果应分开比较。

原始本地牌谱未入库。`tests/test_game_loop_full.py` 根据下述场景重建了已胡离场、立即明杠、补牌自摸的结算窗口，按三番封顶验证四家得分。下文保留修复前的现象和分析。

## 1. 现象

一局牌中玩家 0 先碰了 9 万（第 107 步），随后自己摸到第 4 张 9 万并**立刻杠**
（第 141 步，`kong 9W added`），再自摸 2 万杠上花（第 142 步）。

- 实际四家得分：`[18, -8, 1, -11]`，其中玩家 0 的 18 分全部来自自摸（`9 分/家 × 2 家`）。
- `state.gang_records` 只有一条：
  `GangRecord(gang_id=1, gang_player=0, gang_type=GangKind.ADDED, payments=())`
- **杠钱为 0**，被少算。

### 按本项目的目标规则（房规）

四川麻将血战到底，底分 `base_score = 1`：

| 杠类型 | 定义 | 杠钱 |
|---|---|---:|
| 明杠（碰后杠） | 碰牌后，**本回合摸到第 4 张并立即杠** | **每个仍在场（未胡）的玩家各付 1 × 底分**；已胡离场不付 |
| 补杠 | 碰牌后摸到第 4 张，**当回合不杠、留在手里，之后再杠** | 0 分 |
| 直明杠（点杠） | 别人打出第 4 张，手中 3 张直接杠 | 被杠者付 2 × 底分（保持不变） |
| 暗杠 | 手中 4 张直接杠 | 在场未胡玩家各付 2 × 底分（保持不变） |

本局第 141 步属于“碰后本回合摸到第 4 张并立即杠”，应视为**明杠**收钱。
第 71 步对家（玩家 2）已先胡离场，当时在场未胡的只有玩家 1、玩家 3 两家，
所以玩家 0 应再收 `+1 × 2 = +2` 分。

**期望得分**：`[20, -9, 1, -12]`（总分仍为 0）
**实际得分**：`[18, -8, 1, -11]`

## 2. 根因定位

1. **枚举定义未区分“立即杠”和“延迟补杠”**
   - `engine/gang.py:7-10`：`GangKind` 只有 `EXPOSED / CONCEALED / ADDED` 三种；
   - `engine/game.py:314-338`：`_step_self_kong` 的 `GangKind.ADDED` 分支不判断第 4 张是不是本回合刚摸到的，一律记成 `ADDED`；
   - 被抢杠后补做的路径 `engine/game.py:425-436`（`_complete_added_kong`）同样一律记成 `ADDED`。

2. **`ADDED` 被硬编码为不付钱**
   - `engine/settlement.py:68-70`：`if gang_kind is GangKind.ADDED: return GangRecord(..., payments=())`，金额恒为 0。

3. **规则契约本身写死“补杠不结算杠钱”，没有明杠（碰后第四张立即杠）条目**
   - `docs/rules_contract.md:58-63`（R7）只有：R7.1 直明杠 2 分、R7.2 暗杠每家 2 分、R7.3 补杠不结算杠钱；
   - 缺少“碰后摸到第四张立即杠 = 明杠，在场未胡每家 1 分；留到以后再杠才不付”的条款。

4. **状态其实已有“刚摸到的牌”可用于判定**
   - `engine/state.py:51`：`GameState.last_drawn: list[Tile | None]`；
   - `engine/game.py:447`（岭上牌）、`:586`（普通摸牌）会写入 `last_drawn[player]`；
   - `engine/game.py:177/263` 在打出/碰后等节点清空；
   - 因此判定“立即杠”不需要新增摸牌追踪，只需判断 `state.last_drawn[player] == action.tile`。

5. **界面/日志命名**
   - `play/session.py:37`：`KONG_NAMES = {CONCEALED: "暗杠", EXPOSED: "明杠", ADDED: "补杠"}`，
     会把这种立即杠显示为“补杠”，容易与目标规则口径混淆，修复后需要同步调整展示名。

6. **现有测试把错误规则固化**
   - `tests/test_game_loop_full.py:487-510`：`test_current_player_can_added_kong_without_payment_and_draw_replacement`
     断言 `ADDED` 不付钱；
   - `tests/test_game_loop_full.py:357-363`：也是按 `ADDED = 空 payments` 写的转水测试。

## 3. 复现步骤（可直接回放）

```python
import json
from play.session import replay_hand

d = json.load(open("outputs/play/20261222_191721/hand001_seed275883247.json", encoding="utf-8"))
game, rec = replay_hand(d["seed"], d["dealer"], d["steps"])
st = game.state
print(st.scores)                       # [18, -8, 1, -11]
print(st.gang_records)                 # [(added, payments=())]
```

关键步骤（`steps` 索引）：

| 序号 | 玩家 | 动作 | 说明 |
|---:|---:|---|---|
| 71 | 2 | win | 对家先胡并离场（之后只算 3 人在场） |
| 107 | 0 | pong 9W | 碰 9 万 |
| 141 | 0 | kong 9W，`kong_kind=added` | 摸到第 4 张 9 万后**立即**杠（本 bug） |
| 142 | 0 | self_win | 补牌 2 万，杠上花自摸 |

回放中间状态可确认：第 140 步结束（玩家 1 pass 后）玩家 0 摸到 9 万，
`last_drawn[0] == 9W`，第 141 步立即打出该杠；不是“摸到后留在手里、后来才杠”。

## 4. 修复建议（给实现者）

### 4.1 规则与配置

在 `RuleConfig` / `configs/rules.yaml` 增加可配置项（保持默认与目标规则一致），例如：

```yaml
# 碰后立即杠（明杠）：在场未胡玩家每家支付数量
ming_gang_each: 1
# 延迟补杠每家支付数量（0 = 不结算）
buji_gang_each: 0
```

同步更新 `docs/rules_contract.md` R7：

- 新增“碰后当回合摸到第 4 张并立即杠 = 明杠，在场未胡玩家各付 `base_score × ming_gang_each`”；
- 保留“延迟补杠（摸到第 4 张当回合未杠，之后才杠）不结算”；
- 明确“在场 = `state.won[p] == False` 的玩家，已胡离场不参与杠钱”（沿用 `Game._active_players()`）。

### 4.2 引擎改动点

1. `engine/game.py::_step_self_kong`（约 314-338 行）：
   - 进入 `ADDED` 分支时计算 `immediate = state.last_drawn[player] == action.tile`；
   - 计算杠钱时把 `immediate` 传给 `record_kong_payment`（或新增参数）；
   - 注意“摸到第 4 张后没马上杠、而是先做了别的动作（打牌/碰等）”时，
     `last_drawn` 已被清空或改变，后续再杠会自然落入“延迟补杠 = 0 分”。

2. 抢杠胡路径 `engine/game.py::_step_self_kong` → `PendingRobKong` → `_resolve_rob_kong` → `_complete_added_kong`（425-436 行）：
   - 把 `immediate` 标志存入 `PendingRobKong`；
   - 若有人抢杠，补杠作废、不结算杠钱；
   - 若全部 pass，`_complete_added_kong` 按保存的 `immediate` 结算；
   - `PendingRobKong` 增加字段即可，注意该 dataclass 的序列化/相等性测试。

3. `engine/settlement.py::record_kong_payment`（55-86 行）：
   - `ADDED` 不再直接返回空 `payments`：当 `immediate=True` 时，
     对 `active_players`（排除自己）每人收 `base_score * ming_gang_each`，并写入 `payments`；
   - `immediate=False` 保持空 `payments`；
   - 确保仍满足 `assert_zero_sum(scores)`；
   - 转水（`apply_kong_transfer`）逻辑会自动把非空 `payments` 纳入，验证“明杠后点炮转水”是否仍正确（原先 R9 写着“补杠没有杠钱不转水”，明杠有杠钱则应可转水——请按新契约补测试确认）。

4. `play/session.py:37`：
   - 展示名区分“明杠（碰后立即杠）”与“补杠（延迟）”；如不想动 `GangKind` 枚举，
     可在记录/展示层根据 `payments` 或 `GangRecord` 新字段判断，避免破坏历史 JSON schema。

### 4.3 测试与验收

- 新增 `tests/` 用例：
  1. 碰后同回合摸到第 4 张立即杠 → `gang_records[-1].gang_type == ADDED`，
     `payments` 非空，每个未胡对手各付 `1 * base_score`；已胡玩家不在 `payments` 中；
  2. 碰后摸到第 4 张先打别的牌、以后再杠 → `payments == ()`，0 分；
  3. 立即杠被抢杠 → 杠作废、不付杠钱；
  4. 立即杠全部 pass 完成 → 正常支付且补牌/杠上花链路不变；
  5. 直明杠（2 分）与暗杠（每家 2 分）金额不受影响；
  6. 用本局牌局数据回放回归：最终得分应为 `[20, -9, 1, -12]`。
- 修改/确认既有测试：
  - `tests/test_game_loop_full.py::test_current_player_can_added_kong_without_payment_and_draw_replacement`
    需要区分测试场景是“立即”还是“延迟”，并相应改断言；
  - `tests/test_game_loop_full.py:357-363` 等转水测试若构造的是立即杠，需要同步更新期望。
- 运行：
  ```bash
  .venv/Scripts/python.exe -m pytest tests/test_game_loop_full.py tests/test_rule_config_wiring.py tests/test_s2_no_winner_peek.py -q
  ```
  并重放复现牌局确认分数变为 `[20, -9, 1, -12]`。

## 5. 附带影响与注意事项

- 这是**奖励函数变更**：现役 `v7_ppo` 及规则策略（`v3/v4/v7/v9`、`assistant_det`）均按旧规则
  （碰后杠 0 分）训练/设计，修改后：
  - 竞技场/历史对局的得分口径会变化，需要用同一批对手重跑一次对比；
  - 若继续做 PPO，新奖励下需重新评估或增量训练。
- 历史对局 JSON 记录保存的是动作序列（`steps`），回放时会按新引擎重新结算，
  因此旧日志回放出的分数会与当时界面显示不同；若需审计兼容，建议在 `HandLog` / 回放输出里标注规则版本。
- 其他项目文档提到的“补杠不结算/不转水”需要同步更新：
  `docs/rules_contract.md` R7、R9.4，`configs/rules.yaml` 注释，`docs/concepts.md` R6 相关描述。
- 修复后请同步 Rust 引擎 `rust_engine/src/game.rs`，否则 Python/Rust 规则会分叉
  （`tests/test_rust_engine_parity.py` 会失败）：
  - `record_kong_payment`（约 873-910 行）同样把 `GangKind::Added` 设为空 `payments`，需按立即/延迟区分并给立即杠向未胡玩家各收 `base_score * ming_gang_each`；
  - 调用点约在 621（直明杠）、650（暗杠）、678（立即/延迟补杠）、798（`complete_added_kong` 抢杠全部 pass 后）；
  - 同时检查 `legal_actions`（约 385 行）与 `PendingRobKong` 是否需要在 Rust 侧携带 `immediate` 标志。
