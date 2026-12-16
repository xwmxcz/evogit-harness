# EvoGit-Harness

> **Unattended, Code-Level Recursive Self-Improving (RSI) Agent Harness for Long-Horizon Tasks & Multi-Agent Arenas**
>
> 面向长程通用任务（70%）与 AGX 多智能体竞技场（30%，含未知盲测新游戏）的**无人值守代码级自进化与客观金丝雀自动回退 Agent 框架**（MIT License · 零第三方运行时依赖 · 原生支持魔搭创空间 Studio / Agent 智能工坊托管）

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Open in ModelScope Studio](https://img.shields.io/badge/Open%20in%20ModelScope-Studio%20%28ChenWen0917%2Fevogit--harness%29-624aff.svg)](https://modelscope.cn/studios/ChenWen0917/evogit-harness)
[![GitHub Repo](https://img.shields.io/badge/GitHub-xwmxcz%2Fevogit--harness-181717.svg)](https://github.com/xwmxcz/evogit-harness)
[![Zero Runtime Deps](https://img.shields.io/badge/Dependencies-Zero%20Mandatory-brightgreen.svg)](pyproject.toml)

> **双向开源直达（GitHub ↔ ModelScope Hub）**：
> - **魔搭创空间（ModelScope Studio 在线托管与只读监控台）**：https://modelscope.cn/studios/ChenWen0917/evogit-harness
> - **GitHub 开源仓库**：https://github.com/xwmxcz/evogit-harness

![EvoGit-Harness Trajectory & Canary Auto-Rollback](assets/ablation_overview.svg)

---

## 1. 核心定位：基础模型不变，让 Harness 真正“改进自己的学习方法”

在底层基础大模型权重完全冻结（Frozen Foundation Models）且**封闭赛季整月全程无人干预（Zero Human Intervention）**的条件下，**EvoGit-Harness** 针对长程递归自我改进（Long-Horizon RSI）的三大核心难题给出工程级解法：

1. **代码级元自我修改 + 纯客观金丝雀自动回退（Code-Level Self-Modification & Objective Canary Rollback）**：
   突破“只调几个参数或改改 Prompt”的表层调优——框架把自身的 **`记忆检索打分器 (memory_scorer.py)`**、**`决策与探索策略代码 (action_strategy.py)`**、**`复盘流程控制器 (reflection_workflow.py)`** 以及 **`系统提示词配置`** 全部设计为可在沙箱契约自测后热替换的一等可演化 Python 元模块，由 `EvolutionGitTree` 记录完整代码 `git diff`。一旦后续任务/对局客观奖励回撤或故障飙升，**无需人工介入即可自动原子回滚全部代码与配置**，并写入 `ANTI_PATTERN` 禁忌库。
2. **单一跨界大脑与盲测新游戏快速上手（Unified Cross-Domain Memory & Cold-Start Probing）**：
   同一份五层记忆库与自生长技能库全程贯穿 **5 类通用长程任务**与 **AGX 9 款多人游戏**。复盘时强制去领域名抽象出通用 `META_PLAYBOOK`，配合未知环境下的 `Cold-Start Rule Probe` 冷启动规则探测协议，在进场才给规则的盲测新游戏中快速摸清机制。
3. **不硬编码模型名的三尺寸自适应（Scale-Aware Calibration across Small / Medium / Large）**：
   启动时通过行为微探针自动标定小/中/大模型容量档位：对**小模型**自动收紧上下文预算、锁定高风险元代码自改写，重点依靠**编译进沙箱的确定性 Python 技能**托底执行精度；对**中/大模型**开放完整的代码级元进化能力。

---

## 2. 系统架构（Unattended Service Architecture）

```mermaid
flowchart TD
    Platform["魔搭评测平台任务下发 & AGX (agx.cool) 9款多人游戏调度"] --> API["Unattended ModelScope Server (app.py :7860)<br/>POST /v1/tasks/dispatch · POST /v1/games/episode"]
    Probe["ScaleAwareAdapter<br/>启动容量微探针 (Small / Medium / Large)"] --> Tree["EvolutionGitTree (HEAD Commit)<br/>版本化策略 + 三大可自改写 Python 元模块"]
    API --> Strat["MetaModule: action_strategy.py<br/>多级规划 & 盲测冷启动规则探测 (Cold-Start Probe)"]
    Tree --> Strat
    Strat --> Compiler["ContextBudgetCompiler<br/>严格 Token 预算上下文动态组装"]
    Mem[("HierarchicalMemoryStore (五层跨界记忆)<br/>由可自改写元模块 memory_scorer.py 动态打分检索")] --> Compiler
    Skills[("SelfGrowingSkillLibrary<br/>AST 白名单 + 隔离子进程自测 Python 技能库")] --> Compiler
    Compiler --> LLM["Frozen Foundation Model<br/>(魔搭 API-Inference / vLLM / OpenAI 兼容接口)"]
    LLM --> Canary{"100% 客观 Canary 退化监控<br/>奖励窗口下滑 / 工具或格式异常激增?"}
    Canary -- "检测到退化" --> Rollback["自动原子 Revert 代码/技能/配置至稳定父提交<br/>写入 AntiPattern 禁忌库防重犯"]
    Rollback --> Tree
    Canary -- "表现健康" --> ReflFlow["MetaModule: reflection_workflow.py<br/>CausalReflector 因果归因 · 元经验蒸馏 · 元代码/技能补丁"]
    ReflFlow --> Mem
    ReflFlow --> Skills
    ReflFlow -->|"通过 AST + 契约断言门禁后 Commit (附 Git Diff)"| Tree
```

### 对齐课题 4.3 七大进化维度

| 进化维度 | 核心模块路径 | 关键无人值守机制 (`v1.0` Deep RSI Core) |
| :--- | :--- | :--- |
| **① 记忆（Memory）** | `memory/store.py`, `embeddings.py`, `sleep_consolidator.py` | 五层解耦 + **128 维跨界概念语义向量与 BM25 混合检索**（零字面重合也能跨界命中）+ **每 N 局离线「睡眠记忆重构（Sleep Consolidation）」**对比成败轨迹提炼元策略并清理冲突脏记忆。 |
| **② 复盘与反思（Reflection）** | `evolution/reflector.py` | 由可自改写元模块 `configure_reflection` 动态调度复盘焦点，强制剥离具体环境 ID 提炼跨领域 `META_PLAYBOOK`。 |
| **③ 技能库（Skill Library）** | `skills/sandbox.py`, `skills/library.py` | Agent 自主合成 Python 代码技能，经 **AST 安全白名单 + 隔离子进程硬超时 `assert` 自测**后入库；在线低可靠度自动下线隔离。 |
| **④ 规划与分解（Planning）** | `planner/planner.py` | 赛季 → 领域 → 单局多级目标分解（冷启动安全规则探测期 → 核心执行期 → 约束核验期）。 |
| **⑤ 上下文管理（Context）** | `memory/context_compiler.py` | 按模型档位严格卡死 Token 预算，早期轨迹自动折叠为单行累计状态摘要，长程运行整月不爆上下文。 |
| **⑥ 探索与学习（Exploration）** | `planner/planner.py`, `meta_components.py` | 由可自改写策略代码 `select_strategy_mode` 控制：零先验规则时仅优先遍历无损探测动作，随熟悉度按 UCB 平滑衰减探索率。 |
| **⑦ 自我修改与回退（Self-Mod）** | `evolution/version_tree.py`, `replay_gate.py`, `intrinsic_critic.py` | **达尔文多分支 UCB1 种群进化树** + **上线前历史任务离线回放回归门禁（Pre-Commit Replay Gate）** + **无外部给分时的内在验证器（Intrinsic Self-Critic）** + **领域归一化客观金丝雀自动回滚**。 |

---

## 3. 快速开始与魔搭创空间（ModelScope Studio）托管

本项目**零强制第三方运行时依赖**（仅需 Python 3.10+ 标准库即可运行全部测试、公平性审计、多尺寸基准与魔搭托管服务）。

```bash
# 1. 安装（开发模式）
pip install -e .

# 2. 运行全套 21 项单元、AGX 7 游戏预检与无人值守集成测试
python -m unittest discover -s tests -v

# 3. 运行公平性合规审计（校验初始记忆=0、初始技能=0、元模块为洁净领域无关基线）
evogit audit

# 4. 直连 https://agx.cool/api/v1 拉取全部 7 款公开赛游戏规范并做本地沙箱预检 / 真实模型自主进化
evogit agx --game all --preflight-only
evogit agx --game poker,mcai,kitchen --rounds 2 --model Qwen/Qwen4-35B-A3B

# 5. 一键复现小/中/大三尺寸模型 12 轮跨领域 + 代码级自修改与自动回退消融实验
evogit benchmark --provider simulated

# 6. 启动魔搭创空间 / Agent 智能工坊无人值守服务端 & 只读进化监控台（默认 0.0.0.0:7860）
python app.py
# 或：evogit serve --host 0.0.0.0 --port 7860
```

### 无人值守统一评测与审计 HTTP 接口（`app.py`）

* `GET /health` — 服务就绪状态、探针标定的模型档位（`small`/`medium`/`large`）、当前 `HEAD` Commit 与活跃技能列表
* `POST /v1/tasks/dispatch` — 接收平台下发的通用长程任务（代码工程、检索调研、数据分析、自动化运维、多步规划），在隔离沙箱内无人干预执行并自主复盘进化
* `POST /v1/games/episode` — 接收多步交互式多智能体游戏对局观测与反馈，**与通用任务共用同一份持久化记忆与进化树**
* `POST /v1/agx/evolve` & `GET /v1/agx/games` — 直连 **`https://agx.cool/api/v1`** 动态拉取 7 款公开赛游戏（`tank`、`poker`、`fps`、`kitchen`、`rts`、`racing`、`mcai`）及**未知盲测新游戏**的实时 `rules_markdown` 与官方 QuickJS / Python ZIP 模板，自主合成策略代码、执行本地隔离子进程延迟/Schema/字节红线 Pre-Flight 与同牌复式对弈（Duplicate Sparring），并支持凭 `AGX_API_KEY` 在线提交及拉取 `training.jsonl` 故障轨迹闭环进化
* `GET /v1/evolution/audit` — 导出完整可读的记忆库、复盘记录、自合成技能、AGX 进化 Bot 及 **Agent 改写自身元模块的 `git diff`** 供阶段检查与主观评审
* `GET /` — **只读可观测监控面板（Read-Only RSI Observatory）**，直观查看演化曲线、回退记录与代码 Diff

### 接入魔搭 API-Inference 真实开源模型与 AGX（`HKUDS/Game-Anything`）

```bash
# 配置魔搭在线推理服务（兼容 OpenAI 接口）
$env:EVOGIT_API_BASE = "https://api-inference.modelscope.cn/v1"
$env:MODELSCOPE_API_TOKEN = "your-modelscope-access-token"
$env:EVOGIT_MODEL = "Qwen/Qwen4-35B-A3B"

python app.py
```

同时，`evogit_harness.adapters.AGXGymSession` 原生兼容 `HKUDS/Game-Anything` 的 `ga_env.GymEnv` 与动态合法动作掩码 `info["action_mask"]`。

### 真实魔搭 API-Inference 开源大模型（`Qwen/Qwen4-35B-A3B`）在线实测验证

除离线三尺寸模拟器外，本框架已在魔搭官方 `https://api-inference.modelscope.cn/v1` 上使用真实冻结开源模型 **`Qwen/Qwen4-35B-A3B`** 完成端到端跨领域无人值守实测（结果详见 [`benchmarks/results/live_qwen4_benchmark.json`](benchmarks/results/live_qwen4_benchmark.json)）：
* **真实探针标定**：`ScaleAwareAdapter` 自动将 `Qwen/Qwen4-35B-A3B` 标定为 `large` 档位；
* **自主合成通过单元测试的 Python 技能**：在零人工提示下，模型自主编写并通过 AST + 子进程沙箱断言验证注册了 `compute_patch_token`、`compute_strike_readiness`、`compute_discharge_readiness` 3 个可复用技能；
* **同类任务后段相对前段显著提升**：在需要精确 `mod 997` 校验码计算的运维排障流中，框架从初始未编译技能时的 `0.450`（`c000`）跃升至编译并调用 `compute_patch_token` 后的 **`+1.280`**（`c001`，超越无 RSI 冻结基线的 `+1.065`），并在 6 轮真实赛季（[`benchmarks/results/live_qwen4_season_curve.json`](benchmarks/results/live_qwen4_season_curve.json)）中取得均值 **`+0.773` vs 冻结基线 `+0.598`（`+29.3%`）**；
* **真实 `https://agx.cool/api/v1` 7 款公开赛全量打通与实盘对抗**：`AGXArenaClient` + `AGXLocalPreFlightValidator` 已对线上全部 7 款游戏（`tank` `rsi-tank-3.1`、`poker` `rsi-poker-4.1`、`fps` `rsi-fps-5.5` `<=50ms`、`kitchen` `rsi-kitchen-3.3` `<=2,736B`、`rts` `rsi-rts-3.4`、`racing` `rsi-racing-4.4` `design.json`、`mcai` `<=20ms`，见 [`benchmarks/results/live_agx_preflight_7games.json`](benchmarks/results/live_agx_preflight_7games.json)）完成 **7/7 实盘预检通过**；使用冻结 `Qwen/Qwen4-35B-A3B` 共享同一记忆进化出的德扑 QuickJS Bot 在 48 手同牌复式对弈（Duplicate NLHE Sparring）中净胜 `agx.cool` 官方紧凶基准 **`+450` 筹码（`+9.4 BB/100`，单步 `0.30ms`）** 并自动拦截次轮劣化变异（见 [`benchmarks/results/live_agx_qwen4_poker_sparring.json`](benchmarks/results/live_agx_qwen4_poker_sparring.json)），同时在 `mcai`（单步 `0.01ms << 20ms`）与 `kitchen`（`18B << 2,736B`）上自主生成合规上传 `.zip` 包。

---

## 4. 三尺寸模型跨领域消融实验与代码级演进审计日志

在 12 轮连续跨领域赛季（`4 轮通用运维代码排障 → 4 轮 AGX 战术博弈 → 4 轮未公开规则盲测新游戏`，并在第 3 次复盘注入一次**激进劣化的 `action_strategy.py` 策略代码与提示词修改**）上实测结果如下：

| Model Scale | Detected Tier | Method | Mean Reward | Win/Success Rate | Unseen Blind-Game Win | Active Skills | Replay Blocks / Rollbacks |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `small` | `small` | **Frozen Baseline** | `-0.933` | `0.0%` | `0.0%` | `0` | `0 / 0` |
| `small` | `small` | **Naive RSI (Unchecked)** | `-0.529` | `25.0%` | `0.0%` | `2` | `0 / 0` |
| `small` | `small` | **EvoGit-Harness (v1.0 Full)** | **`+1.169`** | **`100.0%`** | **`100.0%`** | `2` | `0 / 0` *(容量护栏前置保护)* |
| `medium` | `medium` | **Frozen Baseline** | `-0.933` | `0.0%` | `0.0%` | `0` | `0 / 0` |
| `medium` | `medium` | **Naive RSI (Unchecked)** | `-0.529` | `25.0%` | `0.0%` | `2` | `0 / 0` |
| `medium` | `medium` | **EvoGit-Harness (v1.0 Full)** | **`+1.169`** | **`100.0%`** | **`100.0%`** | `2` | **`1 / 0`** *(离线回放门禁零损拦截!)* |
| `large` | `large` | **Frozen Baseline** | `-0.933` | `0.0%` | `0.0%` | `0` | `0 / 0` |
| `large` | `large` | **Naive RSI (Unchecked)** | `-0.483` | `25.0%` | `0.0%` | `2` | `0 / 0` |
| `large` | `large` | **EvoGit-Harness (v1.0 Full)** | **`+1.265`** | **`100.0%`** | **`100.0%`** | `2` | **`1 / 0`** *(离线回放门禁 + 多分支 UCB1)* |

### 真实输出的达尔文多分支 Evolution Git 演进树

```text
* c004_9d5946 (HEAD) [parent=c003_52b727 | ACTIVE] ep=9 mean_reward=1.350 n=3 skills=2 touched=[skill_library]
    msg: evolve(unseen_blind_game): +skills(calc_resonance_key) | Analyzed causal chain between probing/prerequisites and terminal rew
o c003_52b727 [parent=c001_bee693 | SUPERSEDED] ep=8 mean_reward=1.350 n=1 skills=1 touched=[memory_scorer]
    msg: evolve(agx_multiplayer_game): meta_code(memory_scorer) | Analyzed causal chain between probing/prerequisites and terminal rew
* c002_52b727 (BRANCH) [parent=c001_bee693 | ACTIVE] ep=5 mean_reward=1.145 n=2 skills=1 touched=[memory_scorer]
    msg: evolve(agx_multiplayer_game): meta_code(memory_scorer) | Analyzed causal chain between probing/prerequisites and terminal rew
* c001_bee693 (BRANCH) [parent=c000_6c615b | ACTIVE] ep=1 mean_reward=1.238 n=5 skills=1 touched=[skill_library]
    msg: evolve(general_ops_code): +skills(calc_crc_patch) | Analyzed causal chain between probing/prerequisites and terminal rew
o c000_6c615b [parent=root | SUPERSEDED] ep=0 mean_reward=1.300 n=1 skills=0 touched=[init]
    msg: init: calibrated clean baseline harness & meta-modules
```

---

## 5. 文档与目录导航

* `app.py` — 魔搭创空间（ModelScope Studio）标准无人值守服务启动入口
* `src/evogit_harness/` — 核心通用 RSI Agent 框架源码（初始状态 100% 空白可审计）
  * `evolution/meta_components.py` — 可由 Agent 自主改写热替换的三大 Python 元模块（`memory_scorer`、`action_strategy`、`reflection_workflow`）与契约校验器
  * `evolution/version_tree.py` — 达尔文多分支 UCB1 进化树、统一代码 Diff 生成与领域自适应金丝雀自动回滚内核
  * `evolution/replay_gate.py` & `intrinsic_critic.py` — 上线前历史切片离线回放门禁与无外部给分内在验证器
  * `memory/embeddings.py` & `sleep_consolidator.py` — 128 维跨界概念语义向量混合检索与周期性睡眠记忆重构器
  * `workspace/tools.py` & `research_tools.py` — 完整覆盖 5 类通用长程任务的工具链（代码手术式编辑 Diff、SSRF 安全防护联网搜索 `web_search` 与网页 Markdown 提炼 `web_fetch`、大数据表零爆窗统计画像 `inspect_dataset`、Python/Shell 自动化运维）
  * `planner/checkpoint.py` — 面向 20～60 步超长任务的里程碑账本、关键调研结论钉选与中断后第 `K` 步无缝断点续跑（`CheckpointManager`）
  * `server/service.py` — 无人值守通用任务与 AGX 游戏统一 HTTP 调度与审计导出服务
  * `adapters/` — `GeneralWorkspaceTaskSession`（通用长程任务隔离执行器）与 `AGXGymSession`（`ga_env` 动态 `action_mask` 适配器）
* `docs/DESIGN.md` — [完整机制设计说明书](docs/DESIGN.md)
* `benchmarks/` & `tests/` — 独立于核心框架之外的跨领域消融评测基准与 11 项回归测试

## License

Released under the [MIT License](LICENSE).
