# EvoGit-Harness 机制设计说明书（Design Specification · AIHT 2027 课题 4.3）

本文档详细阐述 **EvoGit-Harness** 在基础大模型权重冻结（Frozen Foundation Models）且**封闭赛季全程无人干预（Zero Human Intervention）**的前提下，如何通过纯 Harness 架构设计实现跨长程通用任务（70%）与 AGX 多智能体竞技场（30%，含未知盲测新游戏）的持续自我改进、代码级元学习方法演化与纯客观信号驱动的金丝雀自动回退。

---

## 1. 赛题核心问题与架构准则

课题 4.3 的核心追问是：**基础模型不变，Agent 能否在长期运行中改进自己的学习方法，越用越熟、越做越好，并在改坏自身时及时发现并回退？**

为此，**EvoGit-Harness** 确立四条工程准则：
1. **全程无人值守服务化形态（Unattended Cloud-Hosted Service）**：原生面向魔搭创空间（ModelScope Studio / Agent 智能工坊，`0.0.0.0:7860`）设计，通过标准 HTTP 接口接收平台顺序下发的通用任务流与 AGX 游戏调度，冻结后无需任何人类干预即可自主连续演进一个月。
2. **代码级自我修改（Code-Level Meta-Component RSI）**：突破仅修改超参数或提示词的表层自调优，将 Harness 自身的**记忆打分检索器（`memory_scorer.py`）**、**决策与探索策略代码（`action_strategy.py`）**、**复盘工作流控制代码（`reflection_workflow.py`）**全部设计为可在安全沙箱内自测、热替换并记录真实代码 `git diff` 的一等元模块。
3. **单一跨界持久化大脑（Unified Cross-Domain Brain）**：同一份五层记忆库、自生长技能库与 `EvolutionGitTree` 贯穿 5 类通用长程任务与 9 款 AGX 多人游戏，通过强制去领域名抽象（De-contextualization）实现跨任务与盲测新游戏迁移。
4. **纯客观信号驱动的金丝雀自动回退（Objective Canary Auto-Rollback）**：完全依靠任务/对局客观奖励、工具报错率与结构化解析异常率监控新 Commit，一旦退化立即原子回滚提示词、技能集与元模块 Python 代码。

---

## 2. 七大进化维度机制详解

### 2.1 容量微探针与三尺寸模型通用适配（`ScaleAwareAdapter`）
为严守“不针对特定模型硬编码”规则，`ScaleAwareAdapter` 在启动时发送两道领域无关微探针（结构化约束遵循 + 多步状态追踪），自动标定 `SMALL / MEDIUM / LARGE` 容量档位：
* **`SMALL` 档**：分配紧凑上下文预算（`1600` tokens），锁定高风险元代码自改写，重点依靠**编译进沙箱的确定性 Python 技能**托底小模型算术与逻辑稳定性；
* **`MEDIUM` / `LARGE` 档**：分配 `3200 ~ 5600` tokens 预算，开放完整的策略提示词与三大 Python 元模块代码级自我演化。

### 2.2 五层持久化记忆与可自演化打分器（`HierarchicalMemoryStore`）
记忆库初始 100% 空白，运行中分层沉淀为：
* `ANTI_PATTERN`（反面禁忌层：记录被金丝雀回退的失败自我修改与高危错误动作）
* `WORLD_RULE`（当前环境/游戏已验证的具体机制与状态转移约束）
* `META_PLAYBOOK`（剥离具体环境 ID 后的跨领域通用元策略，`domain_tag="*"`）
* `REFLECTION`（单局因果成败根因诊断）
* `EPISODIC`（短期压缩轨迹摘要，按效用分与时间衰减自动淘汰陈旧低效条目；近重复条目 Jaccard ≥ 0.78 自动合并强化）

检索打分直接调用当前活跃的 `memory_scorer.py` 元模块（`score_memory(lexical, utility, recency, kind, is_unseen_domain)`），允许 Agent 在赛季推进中自主优化其在陌生盲测环境下的跨领域记忆检索权重。

### 2.3 严格预算上下文编译器（`ContextBudgetCompiler`）
在每次调用模型前严格按 Token 预算装填：`系统指令与 JSON 契约 → 当前观测与合法动作集 (action_mask) → 活跃沙箱技能签名 → ANTI_PATTERN / WORLD_RULE / META_PLAYBOOK → 滚动折叠历史（保留最近 3 步明细，早期步骤压缩为单行状态摘要）`，保证连续运行整月不溢出上下文。

### 2.4 安全沙箱自生长技能库（`SkillSandbox` & `SelfGrowingSkillLibrary`）
Agent 在通用任务或游戏中提炼出的可复用 Python 技能，必须先通过 **AST 静态白名单审查**（严禁文件系统/网络/子进程越权导入及双下划线属性逃逸），再在**独立隔离子进程（`-I` 模式 + 2.5s 硬超时）**中通过自带的 `assert` 单元测试方可注册激活；运行时持续追踪调用成功率，低于阈值自动隔离。

### 2.5 多级规划与盲测冷启动探测（`MultiScalePlanner` & `action_strategy.py`）
每步执行前调用可自演化的 `action_strategy.py`（`select_strategy_mode`）：当进入零 `WORLD_RULE` 的新任务或最后 2 款进场才给规则的保密新游戏时，自动切入 `COLD-START RULE PROBE` 模式优先覆盖未尝试的安全探测动作，快速建立环境规则模型，随后按 UCB 规律平滑衰减探索率。

### 2.6 代码级自我修改与客观金丝雀自动回退（`EvolutionGitTree` & `MetaModuleRuntime`）
1. **复盘流程自演化**：每局结束后先执行 `reflection_workflow.py`（`configure_reflection`）动态决定复盘焦点（格式稳固 / 失败反事实归因 / 成功技能提取与跨界迁移）。
2. **契约门禁与代码 Diff 记录**：若复盘器提交了对 `memory_scorer`、`action_strategy` 或 `reflection_workflow` 的新 Python 代码补丁，`MetaModuleRuntime` 先在隔离子进程中运行接口契约断言测试（`META_COMPONENT_CONTRACTS`），通过后由 `EvolutionGitTree` 生成不可变 Commit 并记录完整统一 `code_diff`。
3. **纯客观金丝雀回退**：后续运行中若出现结构化/工具故障激增，或滑动窗口平均奖励低于 `parent.mean_reward - degradation_margin`，系统无需任何人工介入，立即将该 Commit 标记为 `ROLLED_BACK`，**原子恢复父节点的提示词配置、活跃技能集以及三大 Python 元模块代码**，同时将该补丁哈希拉黑并记入 `ANTI_PATTERN` 记忆层。

---

## 3. 魔搭全栈托管与公平性审计

* **魔搭创空间一键部署**：根目录提供标准 `app.py`（默认监听 `0.0.0.0:7860`，原生兼容 `MODELSCOPE_API_TOKEN` 与 `https://api-inference.modelscope.cn/v1`），同时暴露无人值守评测接口（`POST /v1/tasks/dispatch`、`POST /v1/games/episode`、`GET /v1/evolution/audit`）及只读进化审计看板（`GET /`）。
* **公平性一键核验**：`evogit audit` 自动核查初始记忆条目为 0、初始技能为 0、元模块为领域无关洁净基线，所有演化产物均为可读 JSON 与标准 Git Diff，采用 **MIT 许可证** 完全公开。
