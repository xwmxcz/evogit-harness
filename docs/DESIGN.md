# EvoGit-Harness 机制设计说明书（Design Specification）

本文档详细阐述 **EvoGit-Harness** 在基础大模型权重冻结（Frozen Foundation Models）前提下，如何通过纯 Harness 架构设计实现跨长程通用任务与多智能体游戏竞技场（AGX）的持续自我改进、跨领域经验迁移、三尺寸模型自适应以及退化自动回退。

---

## 1. 核心设计哲学

长程递归自我改进（Long-Horizon RSI）的本质矛盾是**“可塑性（Plasticity）与稳定性（Stability）的博弈”**：
* 若只靠上下文堆砌原始轨迹，很快会导致上下文污染、注意力稀释与单任务死记硬背；
* 若放任 Agent 自由改写自身提示词与策略，极易引发格式崩溃（尤其在小模型上）或局部坏补丁永久污染后续整个赛季。

**EvoGit-Harness** 提出三条核心架构准则：
1. **记忆分层与去领域抽象（De-contextualized Memory Hierarchy）**：将具体环境的“物理规则（World Rules）”与跨环境通用的“元认知准则（Meta-Playbooks）”严格解耦。
2. **认知卸载至沙箱代码技能（Cognitive Offloading via Verified Skills）**：将重复易错的计算、校验与状态评估编译为通过单元测试的确定性 Python 技能，弥补小/中模型在精确推理上的短板。
3. **事务级版本化自我修改（Transactional Git-style Self-Modification）**：一切对自身配置与技能集的修改均为可回滚的 Commit，受静态门禁与在线金丝雀监控双重约束。

---

## 2. 七大核心模块机制详解

### 2.1 容量微探针与三尺寸模型自适应（`ScaleAwareAdapter`）
为严守“不针对特定模型名称硬编码”的公平要求，`ScaleAwareAdapter` 在首次连接未知模型时自动发送两道领域无关的微探针（结构化 JSON 约束遵循测试 + 多步状态追踪测试），根据实测得分与延迟将模型自动归入 `SMALL`、`MEDIUM`、`LARGE` 三档：
* **`SMALL` 档**：收紧 `context_token_budget=1600`，限制 `reflection_depth=1`（开放技能合成与记忆沉淀，锁定高风险系统提示词自改写），强制优先调用编译好的确定性技能；
* **`MEDIUM` / `LARGE` 档**：分配 `3200 ~ 5600` Token 预算，逐级开放深层反事实归因与策略参数自调优。

### 2.2 五层持久化记忆与遗忘合并（`HierarchicalMemoryStore`）
全程共享同一份持久化状态，划分为五个正交层级：
1. `ANTI_PATTERN`（反面禁忌层）：记录被回退的失败自我修改与高危错误动作，拥有最高检索优先级；
2. `WORLD_RULE`（环境规则层）：按 `domain_tag` 隔离存储当前任务/游戏已验证的规则与状态转移约束；
3. `META_PLAYBOOK`（跨领域元策略层，`domain_tag="*"`）：复盘时经 `_decontextualize` 剥离特定环境 ID 后的通用策略原语（例如“陌生环境下先执行无副作用探测动作并核验前置条件，再执行不可逆提交”）；
4. `REFLECTION`（因果复盘层）：单局成败根因诊断；
5. `EPISODIC`（短期情景摘要层）：单局压缩轨迹摘要，按 `效用分(0.65) + 时间新鲜度(0.35)` 自动淘汰超量陈旧记录；近重复条目（词集合 Jaccard ≥ 0.78）自动合并并强化效用权重。

**效用信用分配（Credit Assignment）**：每局结束后，对本局实际装入上下文的记忆条目按指数移动平均（EMA）更新 `utility_score`，让真正帮助获胜的经验自然浮出水面，无效经验自然沉底淘汰。

### 2.3 严格预算上下文编译器（`ContextBudgetCompiler`）
每次调用模型前严格计算预算：
1. 固定写入当前策略指令与紧凑 JSON 输出契约；
2. 写入当前观测与动态合法动作集（`legal_actions` / `action_mask`）；
3. 在预算内按优先级依次装入：活跃 Python 技能签名 → `ANTI_PATTERN` → `WORLD_RULE` → 高效用 `META_PLAYBOOK`；
4. 对轨迹历史执行**滚动折叠压缩**：保留最近 3 步完整观测反馈，将更早步骤折叠为单行累计奖励、错误数与动作序列摘要，确保连续运行上百步也不溢出上下文。

### 2.4 安全沙箱自生长技能库（`SkillSandbox` & `SelfGrowingSkillLibrary`）
* **准入双门禁**：Agent 提议的新 Python 技能必须先过 **AST 静态语法树白名单审查**（仅允许 `math`、`json`、`re`、`collections`、`statistics`、`itertools` 等纯计算库，严禁 `os`、`subprocess`、`open`、`eval` 及双下划线属性访问），随后在**独立隔离子进程（`-I` 模式 + 2.5s 硬超时）**中执行自带的 `test_code` 断言自测，全部通过方可激活入库。
* **运行时质量淘汰**：实时统计每次调用成功率（`successes / calls`），若调用 ≥ 3 次且可靠度低于 35%，自动将其隔离下线（`active = False`）。

### 2.5 多级规划与盲测冷启动协议（`MultiScalePlanner`）
* 当检测到进入从未见过的 `env_id` 或该领域 `WORLD_RULE` 数量为 0（例如封闭赛季最后 2 款保密新游戏）时，自动将前 `N` 步切换为 **`COLD-START RULE PROBE`（盲测规则探测模式）**，优先覆盖未尝试过的低风险探测动作以快速建立环境规则模型；
* 随着领域访问次数与已验证规则数增长，按 UCB 形式 $\epsilon_{eff} = \epsilon_0 / \sqrt{1 + 0.6 N_{domain} + 0.5 N_{rules}}$ 平滑降低随机探索率，从“探索学习”自然过渡到“高效利用”。

### 2.6 类 Git 自我修改与金丝雀自动回退（`EvolutionGitTree`）
* **Commit 节点**：每次策略配置或活跃技能集发生变更，均生成带内容哈希指纹的不可变节点 `c{seq}_{sha1[:6]}`，记录父节点指针 `parent_id` 及滑动窗口奖励/格式异常统计。
* **双触发金丝雀自动回退（Canary Auto-Rollback）**：
  1. **结构性故障秒退**：若新 Commit 在单局出现多次 JSON/动作越界解析故障且显著高于父节点基线，无需等窗口填满，当即触发回退；
  2. **滑动奖励退化回退**：当新 Commit 运行满金丝雀观察窗口且平均奖励低于 `parent.mean_reward - degradation_margin` 时，自动将当前 Commit 标记为 `ROLLED_BACK`，将 `HEAD` 指针与活跃技能集原子恢复至稳定父节点，同时把失败配置的指纹拉入黑名单并写入 `ANTI_PATTERN` 记忆层，杜绝重复踩坑。

---

## 3. 公平性与可审计合规保障

* 核心包 `src/evogit_harness/` 初始记忆库条目数为 **0**、初始技能库数量为 **0**、进化树仅含唯一根配置节点；
* 内置 `evogit audit` 命令一键校验初始空白合规状态；
* 评测基准 `benchmarks/` 与核心框架物理隔离，所有进化记录（`memory.json`、`skills.json`、`evolution_tree.json`）均为人类可读的纯文本 JSON，完全满足封闭赛季前后的审查与复现要求。
