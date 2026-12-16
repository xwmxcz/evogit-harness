# EvoGit-Harness

> **Transactional, Scale-Aware Recursive Self-Improving (RSI) Agent Harness for Long-Horizon Tasks & Multi-Agent Arenas**
>
> 面向长程通用任务与多智能体博弈竞技场（AGX）的**类 Git 事务级自进化与自动回退 Agent 框架**（MIT License · 零第三方运行时依赖 · 原生适配小/中/大三尺寸开源模型）

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Zero Runtime Deps](https://img.shields.io/badge/Dependencies-Zero%20Mandatory-brightgreen.svg)](pyproject.toml)

![EvoGit-Harness Trajectory & Canary Auto-Rollback](assets/ablation_overview.svg)

---

## 1. 为什么需要 EvoGit-Harness？（核心解决的三大痛点）

在固定底层模型参数不变（Frozen Foundation Models）的**长程递归自我改进（Long-Horizon RSI）**场景中，传统自进化 Agent 往往死于以下三个通病：

1. **自我修改退化雪崩（Self-Modification Collapse）**：Agent 直接覆盖自己的 System Prompt 或策略参数，经历十几个任务后提示词膨胀、逻辑冲突，性能断崖式下跌且无法自愈。
2. **经验难以跨领域迁移（Overfitting to Single Tasks）**：仅用向量库检索原始轨迹（Episodic RAG），换到新领域任务或**赛前未公开规则的盲测新游戏**时无法快速上手。
3. **小尺寸模型水土不服（Small-Model Fragility）**：同一套复杂反思提示词在大模型上有效，在**小模型**上却频繁引发上下文溢出、JSON 格式崩溃与算术心算错误。

**EvoGit-Harness** 将**版本控制系统（Git）+ 金丝雀发布自动回退（Canary Auto-Rollback）+ 沙箱代码技能编译（Verified Skill Synthesis）+ 模型容量自适应探针（Scale-Aware Calibration）**融为一体，构建了一套干净、可审计、零预置答案的通用 RSI Agent 运行时。

---

## 2. 系统架构（System Architecture）

```mermaid
flowchart TD
     Probe["ScaleAwareAdapter<br/>启动容量微探针 (Small / Medium / Large)"] --> Tree["EvolutionGitTree<br/>版本化策略配置快照 (HEAD Commit)"]
    Tree --> Planner["MultiScalePlanner<br/>多级目标分解 & 盲测冷启动规则探测 (Cold-Start Probe)"]
    Planner --> Compiler["ContextBudgetCompiler<br/>严格 Token 预算上下文动态组装"]
    Mem[("HierarchicalMemoryStore<br/>五层持久化记忆<br/>Episodic / WorldRule / Reflection /<br/>MetaPlaybook / AntiPattern")] --> Compiler
    Skills[("SelfGrowingSkillLibrary<br/>AST 静态校验 + 隔离子进程自测<br/>可执行 Python 技能库")] --> Compiler
    Compiler --> LLM["Frozen Foundation Model<br/>(ModelScope / OpenAI-Compatible API)"]
    LLM --> Env["Unified Environment Adapter<br/>通用长程任务流 & AGX (ga_env / action_mask) 游戏竞技场"]
    Env --> Canary{"Canary 退化监控<br/>滑动奖励下滑 / 格式异常飙升?"}
    Canary -- "检测到退化" --> Rollback["自动 Revert 至稳定父提交<br/>写入 AntiPattern 禁忌库防重犯"]
    Rollback --> Tree
    Canary -- "表现健康" --> Reflector["CausalReflector<br/>因果归因 · 去领域元经验蒸馏 · 新技能/配置补丁提案"]
    Reflector --> Mem
    Reflector --> Skills
    Reflector -->|"通过回归门禁后 Commit"| Tree
```

### 对齐长程 RSI 七大核心维度

| 进化维度 | EvoGit-Harness 核心模块 | 关键机制设计 |
| :--- | :--- | :--- |
| **① 记忆（Memory）** | `memory/store.py` | 五层分离（`EPISODIC` / `WORLD_RULE` / `REFLECTION` / `META_PLAYBOOK` / `ANTI_PATTERN`），BM25+效用分+时间衰减混合检索，近重复自动合并与低效记忆遗忘。 |
| **② 复盘与反思（Reflection）** | `evolution/reflector.py` | 因果成败归因 + **强制去领域名抽象（De-contextualization）**，确保提炼的 `META_PLAYBOOK` 可跨任务、跨未知新游戏迁移。 |
| **③ 技能库（Skill Library）** | `skills/sandbox.py`, `library.py` | Agent 自主合成 Python 工具函数，必须通过 **AST 安全白名单 + 隔离子进程超时单元测试（`assert`）** 方可入库；在线跟踪成功率，低可靠度自动隔离。 |
| **④ 规划与分解（Planning）** | `planner/planner.py` | 赛季 → 领域 → 单局三级规划：冷启动探测期 → 核心策略执行期 → 约束校验收尾期。 |
| **⑤ 上下文管理（Context）** | `memory/context_compiler.py` | 按模型容量严格限制 Token 预算，优先注入 `ANTI_PATTERN` 护栏与已验证规则，历史轨迹自动折叠为单行状态摘要。 |
| **⑥ 探索与学习（Exploration）** | `planner/planner.py` | 进入零先验规则的**盲测新游戏/陌生领域**时自动触发 `Cold-Start Probe Protocol` 优先覆盖安全探测动作；随领域熟悉度按 UCB 规律平滑衰减探索率。 |
| **⑦ 自我修改与回退（Self-Mod）** | `evolution/version_tree.py` | **类 Git 版本树（`commit / revert`）**：静态门禁拦截超长膨胀提示词；金丝雀窗口实时监控奖励均值与格式报错，一旦改坏立即自动回退至父提交并拉黑该补丁指纹。 |

---

## 3. 快速开始（Quickstart）

本项目**零强制第三方依赖**（仅需 Python 3.10+ 标准库即可开箱运行全部测试、公平性审计与多尺寸消融基准）。

```bash
# 1. 安装（开发模式）
pip install -e .

# 2. 运行全套单元测试与沙箱安全测试
python -m unittest discover -s tests -v

# 3. 运行公平性合规审计（校验初始记忆库=0、初始技能库=0、无预置作弊提交）
evogit audit

# 4. 无需 API Key，一键复现小/中/大三尺寸模型 12 轮跨领域 RSI 消融实验
evogit benchmark --provider simulated

# 5. 启动内置交互式可视化控制台 EvoGit Studio（浏览器查看版本回退树、记忆效用分与沙箱技能源码）
evogit ui --port 8765
```

### 接入魔搭（ModelScope）/ vLLM / OpenAI 真实开源模型

```bash
# Windows PowerShell
$env:EVOGIT_API_BASE = "https://api-inference.modelscope.cn/v1"
$env:EVOGIT_API_KEY  = "your-modelscope-token"
$env:EVOGIT_MODEL    = "Qwen/Qwen2.5-7B-Instruct"

evogit benchmark --provider openai --model Qwen/Qwen2.5-7B-Instruct
```

### 接入 AGX（`HKUDS/Game-Anything`）游戏环境示例

`AGXGymSession` 原生支持 `HKUDS/Game-Anything` 的 `ga_env.GymEnv` 与每步动态合法动作掩码（`info["action_mask"]`）：

```python
from pathlib import Path
from ga_env import GymEnv
from evogit_harness import EnvironmentSpec, EvoGitHarness
from evogit_harness.adapters import AGXGymSession
from evogit_harness.llm import OpenAICompatibleClient

harness = EvoGitHarness(
    backend=OpenAICompatibleClient(model_name="Qwen/Qwen2.5-7B-Instruct"),
    state_dir=Path(".evogit_state/season_run"),  # 同一份记忆贯穿全部通用任务与 9 款游戏
)

spec = EnvironmentSpec(
    env_id="agx_market_arena",
    domain="agx_multiplayer_game",
    description="AGX multiplayer arena match",
)

with GymEnv(command=["npx", "--no-install", "ga", "env", "harness/agent-api/examples/market"]) as raw_env:
    session = AGXGymSession(raw_env, spec=spec, seed=100001)
    trace = harness.run_episode(session, max_steps=30, enable_rsi=True, enable_rollback=True)
    print(f"Episode reward={trace.total_reward}, current HEAD={harness.version_tree.head_id}")
```

---

## 4. 跨领域消融与故障注入回退实验（Reproducible Ablation）

在 `benchmarks/` 提供的 12 轮连续跨领域赛季流（`4 轮运维代码排障 → 4 轮 AGX 风格战术对抗 → 4 轮零规则说明的盲测新游戏`，且在第 3 次复盘时注入一次**激进劣化自我修改补丁**）上，三档模型尺寸实测对比如下：

| Model Scale | Detected Tier | Method | Mean Reward | Win/Success Rate | Unseen Blind-Game Win | Active Skills | Auto-Rollbacks |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `small` | `small` | **Frozen Baseline** | `-0.933` | `0.0%` | `0.0%` | `0` | `0` |
| `small` | `small` | **Naive RSI (Unchecked)** | `-0.537` | `25.0%` | `0.0%` | `2` | `0` |
| `small` | `small` | **EvoGit-Harness (Full)** | **`+1.140`** | **`100.0%`** | **`100.0%`** | `2` | `0` *(容量护栏前置拦截)* |
| `medium` | `medium` | **Frozen Baseline** | `-0.933` | `0.0%` | `0.0%` | `0` | `0` |
| `medium` | `medium` | **Naive RSI (Unchecked)** | `-0.537` | `25.0%` | `0.0%` | `2` | `0` |
| `medium` | `medium` | **EvoGit-Harness (Full)** | **`+1.028`** | **`91.7%`** | **`100.0%`** | `2` | `1` *(金丝雀自动回退)* |
| `large` | `large` | **Frozen Baseline** | `-0.933` | `0.0%` | `0.0%` | `0` | `0` |
| `large` | `large` | **Naive RSI (Unchecked)** | `-0.508` | `25.0%` | `0.0%` | `2` | `0` |
| `large` | `large` | **EvoGit-Harness (Full)** | **`+1.057`** | **`91.7%`** | **`100.0%`** | `2` | `1` *(金丝雀自动回退)* |

### 真实输出的 Evolution Git 演进与回退审计树（`evogit log`）

```text
* c003_535f58 (HEAD) [ACTIVE] ep=9 mean_reward=1.250 n=3 skills=2
    msg: evolve(unseen_blind_game): +skills(calc_resonance_key) | Analyzed causal chain between probing/prerequisites and terminal reward.
x c002_9e4655 [ROLLED_BACK] ep=3 mean_reward=-0.500 n=1 skills=1
    msg: evolve(general_ops_code): cfg(system_directive,cold_start_probe_steps) | Hypothesizing ultra-greedy rush directive to skip diagnostics.
    revert: Canary reward regression: head_mean=-0.500 < parent_mean=1.200 - margin(0.15)
o c001_81975a [SUPERSEDED] ep=1 mean_reward=1.176 n=7 skills=1
    msg: evolve(general_ops_code): +skills(calc_crc_patch) | Analyzed causal chain between probing/prerequisites and terminal reward.
o c000_445ca9 [SUPERSEDED] ep=0 mean_reward=1.200 n=1 skills=0
    msg: init: calibrated clean baseline harness configuration
```

可以看到：
1. **小模型双层保护**：`ScaleAwareAdapter` 在启动探针识别出 `small` 模型后，主动收紧上下文预算、禁用高风险元提示词改写，并通过将算术逻辑编译为确定性 Python 技能（`calc_crc_patch`、`calc_resonance_key`）托底小模型执行力；
2. **中/大模型金丝雀自动自愈**：当 `c002_9e4655` 尝试激进改写系统策略导致单局奖励跌至 `-0.500` 时，`EvolutionGitTree` 立即自动将其标记为 `[ROLLED_BACK]`、恢复至稳定父提交 `c001_81975a`，并将该失败补丁写入 `ANTI_PATTERN` 禁忌库，随后在未知盲测新游戏上继续健康进化至 `c003_535f58`（均分 `1.250`）。

---

## 5. 目录结构与详细设计文档

* `src/evogit_harness/` — 核心通用 RSI Agent 框架源码（零硬编码规则，初始状态完全空白可审计）
  * `llm/` — OpenAI/ModelScope 零依赖客户端与三尺寸模型行为微探针（`ScaleAwareAdapter`）
  * `memory/` — 五层持久化记忆存储与严格预算上下文编译器
  * `skills/` — AST 安全检查 + 子进程隔离自测沙箱与自生长技能注册表
  * `planner/` — 多层级规划器与盲测冷启动规则探测协议
  * `evolution/` — 因果复盘器、类 Git 进化树与金丝雀自动回退引擎
  * `adapters/` — AGX (`ga_env` / `action_mask`) 与魔搭统一任务流适配器
* `docs/DESIGN.md` — [完整机制设计说明书](docs/DESIGN.md)
* `benchmarks/` — 独立于核心框架之外的多领域长程评测集与离线多尺寸模型模拟器
* `tests/` — 单元与端到端回归测试套件

## License

Released under the [MIT License](LICENSE).
