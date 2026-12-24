# 四川麻将（血战到底）算牌底座与 AI 决策引擎 · `stefanie` 分支

本分支在完整保留**规则引擎 + 新一代结构化算牌底座 + 辅助器/复盘工作台 + v7 Rust/GPU 强化学习栈**的前提下，清理了历史 S4/S5 归档权重、旧实验脚本与根目录冗余文档。

---

## 目录结构一览（每个文件夹放什么）

### 1. 核心规则与双端引擎（真相源）
| 目录 | 放什么文件 | 说明 |
| :--- | :--- | :--- |
| `engine/` | 血战到底 Python 核心规则引擎 | 牌山、换三张、定缺、合法动作、胡牌/听牌判定、番型与杠钱结算（含碰后立即杠=明杠1分） |
| `rust_engine/` | Rust (`mahjong_rust`) 高速等价引擎 | 与 `engine/` 逐帧零误差等价，支持 `RustVecEnv` 批量自博弈与原生 `encoder.v7` 特征编码 |
| `configs/` | `rules.yaml` 等规则配置 | 底分、封顶番数、自摸加底/加番、明杠/补杠支付配置 |

### 2. 新一代算牌与决策架构（核心主线）
| 目录 | 放什么文件 | 说明 |
| :--- | :--- | :--- |
| `decision_core/` | 统一无泄漏算牌与特征底座 | 公共状态投影（`adapters/`）、算牌与读牌推理（`inference/`：牌位/花色压力/对手牌河证据/听牌与大牌信念/联合传播）、候选动作后果（`candidates.py`）、策略上下文与张量投影（`projections/`） |
| `decision_strategy/` | 基于底座的策略与残局精确算牌 | 结合 `decision_core` 与精确算牌的出牌/开局/碰杠决策，含残局位图联合枚举（`endgame.py`） |
| `decision_review/` | 决策复盘与算牌分析工作台（Web） | 交互式逐手复盘界面，实时展示候选动作、对手信念、残局联合枚举结果与策略对比 |

### 3. 辅助器、策略接口与本地实战界面
| 目录 | 放什么文件 | 说明 |
| :--- | :--- | :--- |
| `assistant/` | 规则辅助器核心 & `zoo/` 历史基准库 | 换三张 `swap_v2`、定缺 `void_v3`、换牌已知追踪 `known_holdings`、已胡家反推 `winner_inference`、危险度 `danger`、出牌 EV `discard_v2` 与 `zoo/` 基准对手 |
| `play/` | 本地人机对局牌桌（Web, 端口 `8770`） | 实时与 `top_mix` / `assistant` / `v7_ppo` 对局，内置双引擎辅助建议与人工标错记录 |
| `policies/` | 统一策略接口与模型封装 | 决策边界 `decision_boundary.py`、规则策略 `rule_policy*.py`、v7 神经策略 `tile_seq_policy.py` |
| `state/` | 637 动作空间与协议编码层 | `action_space.py`（全项目统一 637 动作 ID 映射）、无泄漏状态适配与传统编码兼容层 |

### 4. v7 神经网络、自博弈训练与看板
| 目录 | 放什么文件 | 说明 |
| :--- | :--- | :--- |
| `learning/` | 神经网络模型与数据集构建 | 含 v7 `TileSeqNet`（`models/tile_seq_net.py`）及兼容训练数据构造（`datasets/dataset_builder.py`） |
| `selfplay/` | 对局采样与结构化决策记录器 | 含 `data_recorder.py`（输出附带 `decision_core` 元数据的决策记录） |
| `training_artifacts/` | v7 现役权重与飞轮注册表 | `v7_league/registry.json`（代际冠军账本）与 `v7_rust_run1/`（现役验证权重与战报） |
| `dashboard/` | 训练与迭代看板（Web, 端口 `8780`） | 查看代际演进曲线、成果文件预览/下载、锦标赛战报与 4 桶错题本、Git 迭代记录 |

### 5. 工具、文档、测试与运行数据
| 目录 | 放什么文件 | 说明 |
| :--- | :--- | :--- |
| `tools/` | 核心训练、评测与回放脚本 + 麻将牌图 | 仅保留活跃工具：`run_arena_tournament.py`、`arena_integrity.py`、`eval_paired.py`、`train_v7_ppo.py`、`train_v7_sl.py`、`generate_v7_sl_data.py`、`promote_v7_gen.py`、`replay.py`、`random_playout.py` 及 `mahjong_tiles/` 牌面图 |
| `tests/` | 全套自动化回归测试 | 引擎规则、`decision_core/strategy/review`、辅助器、锦标赛与晋级门禁、看板单测 |
| `docs/` | 规则契约、架构文档、BUG 记录与参考资料 | `rules_contract.md`、`decision_feature_contract.md`、`decision_core_migration.md`、`v7_iteration_flywheel_review.md`、`bugs/`、`reference_videos/` 等 |
| `data/` | 固定基准牌山数据集 | 用于横向回归对比的 2,000 副参考牌山 |
| `outputs/` | 本地运行产出（不入 Git） | 对局日志、临时战报、本地自博弈分片与标错记录 |

---

## 常用启动命令

```powershell
# 1. 运行全套单元测试
python -m pytest -q

# 2. 启动新一代决策复盘与算牌工作台
python -m decision_review.server

# 3. 启动本地实战对局牌桌 (http://127.0.0.1:8770)
python -m play.server

# 4. 启动训练与迭代看板 (http://127.0.0.1:8780)
python -m dashboard.server

# 5. 运行多策略同牌 4 轮转锦标赛评测
python tools/run_arena_tournament.py --policies assistant_det,v7_ppo,v9_flush_push_cal_det --deals 100 --workers 4 --no-s4 --out outputs/arena_test.json
```
