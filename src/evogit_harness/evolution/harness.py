"""Unified Unattended Long-Horizon Recursive Self-Improving Agent Harness (v1.0 Deep Core).

Integrates:
1. Five-stratum Semantic-Vector + BM25 Hybrid Memory & Periodic Sleep Consolidation
2. Hot-swappable Self-Modifying Meta-Components (`memory_scorer`, `action_strategy`, `reflection_workflow`)
3. Intrinsic Self-Critic (evaluates quality even when external competition rewards are withheld!)
4. Pre-Commit Offline Historical Replay Regression Gate (`OfflineReplayRegressionGate`)
5. Darwinian Multi-Branch UCB1 Evolution Tree with Domain-Aware Canary Auto-Rollback
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..llm.client import LLMBackend, extract_json_object
from ..llm.scale_adapter import CalibrationReport, ScaleAwareAdapter
from ..memory.context_compiler import ContextBudgetCompiler
from ..memory.sleep_consolidator import SleepConsolidationReport, SleepMemoryConsolidator
from ..memory.store import HierarchicalMemoryStore
from ..planner.checkpoint import CheckpointManager, LongHorizonCheckpoint
from ..planner.planner import MultiScalePlanner
from ..skills.library import SelfGrowingSkillLibrary
from ..types import (
    ActionStep,
    EnvironmentSpec,
    EpisodeTrace,
    HarnessPolicyConfig,
    MemoryKind,
    ModelTier,
)
from .intrinsic_critic import IntrinsicTrajectoryCritic
from .meta_components import MetaModuleRuntime, default_meta_code_snapshot
from .reflector import CausalReflector
from .replay_gate import OfflineReplayRegressionGate
from .version_tree import EvolutionGitTree


@dataclass
class StepOutcome:
    """Standardized step feedback returned by any task or AGX game adapter."""

    observation: str
    reward: float
    done: bool
    legal_actions: list[str] = field(default_factory=list)
    success: bool = False
    info: dict[str, Any] = field(default_factory=dict)


class EnvironmentSession(Protocol):
    """Unified environment interface spanning General Tasks and AGX Multiplayer Games."""

    spec: EnvironmentSpec

    def reset(self) -> tuple[str, list[str]]: ...

    def step(self, action: str, action_args: dict[str, Any]) -> StepOutcome: ...


class EvoGitHarness:
    """Persistent, unattended, multi-branch RSI Agent Harness."""

    def __init__(
        self,
        backend: LLMBackend,
        state_dir: Path | None = None,
        *,
        canary_window: int = 2,
        degradation_margin: float = 0.15,
        max_active_branches: int = 3,
        sleep_interval: int = 4,
        enable_replay_gate: bool = True,
    ) -> None:
        self.backend = backend
        self.state_dir = state_dir
        self.enable_replay_gate = enable_replay_gate
        if self.state_dir:
            self.state_dir.mkdir(parents=True, exist_ok=True)

        self.scale_adapter = ScaleAwareAdapter()
        self.calibration: CalibrationReport
        initial_cfg: HarnessPolicyConfig
        self.calibration, initial_cfg = self.scale_adapter.calibrate(self.backend)

        mem_path = self.state_dir / "memory.json" if self.state_dir else None
        skill_path = self.state_dir / "skills.json" if self.state_dir else None
        tree_path = self.state_dir / "evolution_tree.json" if self.state_dir else None
        replay_path = self.state_dir / "replay_bank.json" if self.state_dir else None

        self.memory = HierarchicalMemoryStore(storage_path=mem_path)
        self.skills = SelfGrowingSkillLibrary(storage_path=skill_path)
        self.meta_runtime = MetaModuleRuntime(sandbox=self.skills.sandbox)
        self.version_tree = EvolutionGitTree(
            initial_config=initial_cfg,
            initial_meta_code=self.meta_runtime.snapshot,
            storage_path=tree_path,
            canary_window=canary_window,
            degradation_margin=degradation_margin,
            max_active_branches=max_active_branches,
        )
        self.meta_runtime.activate_snapshot(self.version_tree.current_meta_code())

        self.context_compiler = ContextBudgetCompiler()
        self.planner = MultiScalePlanner()
        self.reflector = CausalReflector()
        self.intrinsic_critic = IntrinsicTrajectoryCritic()
        self.replay_gate = OfflineReplayRegressionGate(storage_path=replay_path)
        self.sleep_consolidator = SleepMemoryConsolidator(sleep_interval=sleep_interval)
        ckpt_dir = self.state_dir / "checkpoints" if self.state_dir else None
        self.checkpoints = CheckpointManager(checkpoint_dir=ckpt_dir)

        self._domain_episodes: Counter[str] = Counter()
        self._recent_traces: list[EpisodeTrace] = []
        self.sleep_reports: list[SleepConsolidationReport] = []
        self.replay_rejections: list[str] = []
        self.episode_counter: int = sum(len(c.window_rewards) for c in self.version_tree.commits)

    @property
    def model_tier(self) -> ModelTier:
        return self.calibration.tier

    def audit_clean_initial_state(self) -> tuple[bool, str]:
        """Verify Topic 4.3 fairness compliance: zero preloaded memories, skills, replays, or commits."""
        if len(self.memory) != 0:
            return False, f"Initial memory store is non-empty ({len(self.memory)} items)."
        if len(self.skills) != 0:
            return False, f"Initial skill library is non-empty ({len(self.skills)} skills)."
        if len(self.replay_gate) != 0:
            return False, f"Initial replay regression bank is non-empty ({len(self.replay_gate)} cases)."
        if len(self.version_tree.commits) != 1:
            return False, "Version tree contains pre-baked evolution commits."
        if self.version_tree.current_meta_code() != default_meta_code_snapshot():
            return False, "Meta-components differ from clean domain-agnostic baseline."
        return True, "Clean compliant initial state verified."

    def run_episode(
        self,
        env: EnvironmentSession,
        *,
        max_steps: int = 12,
        enable_rsi: bool = True,
        enable_rollback: bool = True,
        unlabeled_reward: bool = False,
        checkpoint_key: str | None = None,
        resume_from_checkpoint: bool = True,
        interrupt_after_steps: int | None = None,
    ) -> EpisodeTrace:
        """Execute one unattended task or AGX match with durable long-horizon checkpointing.

        - If `checkpoint_key` is provided and an incomplete checkpoint exists on disk,
          execution resumes seamlessly from `ckpt.next_step_index` without losing steps,
          milestones, or pinned research findings.
        - `interrupt_after_steps` supports deterministic fault-tolerance testing of mid-run
          container restarts.
        """
        t0 = time.perf_counter()
        existing_ckpt = (
            self.checkpoints.load(checkpoint_key)
            if (checkpoint_key and resume_from_checkpoint)
            else None
        )
        resuming = existing_ckpt is not None and not existing_ckpt.completed

        if not resuming:
            self.episode_counter += 1
            self._domain_episodes[env.spec.domain] += 1
        ep_idx = max(1, self.episode_counter)

        # 0. Select active evolutionary branch via UCB1 and sync its skills & meta-code!
        if enable_rsi and not resuming:
            selected_branch = self.version_tree.select_branch_ucb()
            self.skills.sync_active_set(selected_branch.active_skills)
            self.meta_runtime.activate_snapshot(self.version_tree.current_meta_code())

        policy = self.version_tree.current_config()
        plan = self.planner.plan_episode(env.spec, self.memory, policy)
        known_world_rules = self.memory.count_by_kind(MemoryKind.WORLD_RULE, domain_tag=env.spec.domain)
        is_unseen_domain = known_world_rules == 0

        if resuming and existing_ckpt is not None:
            ckpt = existing_ckpt
            if not hasattr(env, "workspace_dir"):
                env.reset()
                for prev_s in ckpt.steps:
                    env.step(prev_s.action, prev_s.action_args)
            obs = ckpt.last_observation
            legal_actions = list(ckpt.legal_actions) or list(env.spec.available_actions)
            steps = list(ckpt.steps)
            used_memory_ids = set(ckpt.used_memory_ids)
            tried_actions = list(ckpt.tried_actions)
            total_reward = ckpt.total_reward
            malformed_count = ckpt.malformed_outputs
            tool_errors = ckpt.tool_errors
            episode_success = ckpt.episode_success
            start_step = ckpt.next_step_index
        else:
            obs, legal_actions = env.reset()
            if not legal_actions:
                legal_actions = list(env.spec.available_actions)
            ckpt = LongHorizonCheckpoint(
                episode_id=f"ep_{ep_idx:04d}_{env.spec.env_id}",
                env_id=env.spec.env_id,
                domain=env.spec.domain,
                next_step_index=0,
                last_observation=obs,
                legal_actions=list(legal_actions),
            )
            steps = []
            used_memory_ids = set()
            tried_actions = []
            total_reward = 0.0
            malformed_count = 0
            tool_errors = 0
            episode_success = False
            start_step = 0

        if hasattr(env, "bind_checkpoint"):
            env.bind_checkpoint(ckpt)

        interrupted = False
        for step_idx in range(start_step, max_steps):
            if interrupt_after_steps is not None and (step_idx - start_step) >= interrupt_after_steps:
                interrupted = True
                break

            base_subgoal, _ = plan.subgoal_for_step(step_idx, max_steps)

            try:
                strat_out = self.meta_runtime.select_strategy_mode(
                    step_idx,
                    max_steps,
                    known_world_rules,
                    malformed_count + tool_errors,
                    legal_actions,
                    tried_actions,
                    policy.cold_start_probe_steps,
                )
            except Exception:
                strat_out = {"mode": "exploit", "is_probe": False, "recommended_probe": None}

            is_probe = bool(strat_out.get("is_probe", False))
            strategy_mode = str(strat_out.get("mode", "probe" if is_probe else "exploit"))
            recommended_probe = strat_out.get("recommended_probe")

            active_skills = self.skills.active_skills(domain_tag=env.spec.domain)
            compiled = self.context_compiler.compile(
                env_spec=env.spec,
                observation=obs,
                legal_actions=legal_actions,
                history=steps,
                policy=policy,
                memory_store=self.memory,
                skills=active_skills,
                subgoal=f"[{strategy_mode.upper()}] {base_subgoal}",
                is_probe_step=is_probe,
                current_episode=ep_idx,
                scorer_fn=self.meta_runtime.score_memory,
                is_unseen_domain=is_unseen_domain,
                scratchpad_text=ckpt.format_scratchpad(),
            )
            used_memory_ids.update(compiled.retrieved_memory_ids)

            thought, action, action_args, skill_name, skill_out, had_parse_err = self._decide_step(
                compiled_system=compiled.system_prompt,
                compiled_user=compiled.user_prompt,
                legal_actions=legal_actions,
                tried_actions=set(tried_actions),
                is_probe=is_probe,
                recommended_probe=recommended_probe if isinstance(recommended_probe, str) else None,
            )
            if had_parse_err:
                malformed_count += 1

            if action not in tried_actions:
                tried_actions.append(action)

            outcome = env.step(action, action_args)
            total_reward += outcome.reward
            episode_success = episode_success or outcome.success
            env_err = outcome.info.get("error")
            if env_err:
                tool_errors += 1

            steps.append(
                ActionStep(
                    step_index=step_idx,
                    observation=obs,
                    thought=thought,
                    action=action,
                    action_args=action_args,
                    strategy_mode=strategy_mode,
                    skill_invoked=skill_name,
                    skill_output=skill_out,
                    reward=0.0 if unlabeled_reward else outcome.reward,
                    error="malformed_llm_json" if had_parse_err else env_err,
                    is_probe_step=is_probe,
                )
            )

            obs = outcome.observation
            if outcome.legal_actions:
                legal_actions = outcome.legal_actions

            # Persist durable step checkpoint atomically!
            ckpt.next_step_index = step_idx + 1
            ckpt.last_observation = obs
            ckpt.legal_actions = list(legal_actions)
            ckpt.total_reward = round(total_reward, 4)
            ckpt.malformed_outputs = malformed_count
            ckpt.tool_errors = tool_errors
            ckpt.episode_success = episode_success
            ckpt.completed = bool(outcome.done)
            ckpt.tried_actions = list(tried_actions)
            ckpt.used_memory_ids = sorted(used_memory_ids)
            ckpt.steps = list(steps)
            if checkpoint_key:
                self.checkpoints.save(checkpoint_key, ckpt)

            if outcome.done:
                break

        elapsed = time.perf_counter() - t0
        trace = EpisodeTrace(
            episode_id=ckpt.episode_id,
            env_spec=env.spec,
            commit_id=self.version_tree.head_id,
            model_tier=self.model_tier,
            steps=steps,
            total_reward=round(total_reward, 4),
            success=episode_success,
            malformed_outputs=malformed_count,
            tool_errors=tool_errors,
            elapsed_sec=round(elapsed, 4),
        )

        if interrupted:
            trace.summary = f"Paused at checkpoint step {ckpt.next_step_index} (ready to resume)."
            return trace
        ckpt.completed = True
        if checkpoint_key:
            self.checkpoints.save(checkpoint_key, ckpt)

        # Evaluate via Intrinsic Self-Critic when external reward is withheld!
        intrinsic_eval = self.intrinsic_critic.evaluate(trace)
        effective_reward = intrinsic_eval.surrogate_reward if unlabeled_reward else total_reward
        effective_success = intrinsic_eval.inferred_success if unlabeled_reward else episode_success

        # Harvest replay regression checkpoint from this episode
        if enable_rsi:
            self.replay_gate.harvest_from_trace(trace, inferred_success=effective_success)
        self._recent_traces.append(trace)
        if len(self._recent_traces) > 16:
            self._recent_traces = self._recent_traces[-16:]

        # 1. Autonomous credit assignment on retrieved memories
        self.memory.update_utility(
            list(used_memory_ids),
            episode_success=effective_success,
            reward_delta=effective_reward,
        )

        # 2. Domain-Aware Objective / Intrinsic Canary Auto-Rollback check
        rolled_back, failed_commit, reason = self.version_tree.record_outcome_and_check_canary(
            reward=effective_reward,
            malformed_outputs=malformed_count,
            domain=env.spec.domain,
            episode_success=effective_success,
            enable_rollback=enable_rollback and enable_rsi,
        )
        if rolled_back and failed_commit is not None:
            self.skills.sync_active_set(self.version_tree.head.active_skills)
            self.meta_runtime.activate_snapshot(self.version_tree.current_meta_code())
            self.memory.add(
                MemoryKind.ANTI_PATTERN,
                f"Avoid rolled-back branch '{failed_commit.message}': {reason}",
                domain_tag="*",
                tags=["rollback", "self_mod_guard"],
                episode_index=ep_idx,
                source_commit=failed_commit.commit_id,
                initial_utility=0.95,
            )
            trace.summary = f"Canary Auto-Rollback -> pruned {failed_commit.commit_id} ({reason})"
            return trace

        # 3. Post-episode reflection, Pre-Commit Offline Replay Gate & Multi-Branch Evolution
        if enable_rsi:
            self._evolve_after_episode(trace, ep_idx, enable_rollback=enable_rollback)

            # 4. Periodic Sleep Memory Consolidation cycle
            if self.sleep_consolidator.should_sleep(ep_idx):
                rep = self.sleep_consolidator.consolidate(
                    memory_store=self.memory,
                    recent_traces=self._recent_traces,
                    backend=self.backend,
                    episode_index=ep_idx,
                    current_commit=self.version_tree.head_id,
                )
                self.sleep_reports.append(rep)

        return trace

    def _decide_step(
        self,
        *,
        compiled_system: str,
        compiled_user: str,
        legal_actions: list[str],
        tried_actions: set[str],
        is_probe: bool,
        recommended_probe: str | None = None,
    ) -> tuple[str, str, dict[str, Any], str | None, str | None, bool]:
        messages = [
            {"role": "system", "content": compiled_system},
            {"role": "user", "content": compiled_user},
        ]
        had_parse_err = False
        skill_name: str | None = None
        skill_out: str | None = None

        try:
            resp = self.backend.complete(messages, temperature=0.15, max_tokens=512, json_mode=True)
            parsed = extract_json_object(resp.content)
        except Exception:
            had_parse_err = True
            if is_probe:
                fallback = (
                    recommended_probe
                    or self.planner.pick_untried_probe_action(legal_actions, tried_actions)
                    or (legal_actions[0] if legal_actions else "noop")
                )
            else:
                fallback = legal_actions[0] if legal_actions else "noop"
            return "Fallback recovery after malformed output", fallback, {}, None, None, True

        thought = str(parsed.get("thought", "")).strip()
        req_skill = parsed.get("skill")
        if isinstance(req_skill, str) and req_skill.strip() and req_skill.lower() != "null":
            skill_name = req_skill.strip()
            skill_input = parsed.get("skill_input") or {}
            ok, res, err = self.skills.invoke(skill_name, skill_input)
            skill_out = str(res) if ok else f"SKILL_ERR:{err}"

            if ok and isinstance(res, dict) and "recommended_action" in res:
                cand_act = str(res["recommended_action"])
                if not legal_actions or cand_act in legal_actions:
                    parsed["action"] = cand_act
                if isinstance(res.get("action_args"), dict):
                    parsed["action_args"] = res["action_args"]
            elif ok:
                # Two-phase Tool-Use Feedback: feed exact Python skill return value back to the real LLM!
                followup_msgs = [
                    {"role": "system", "content": compiled_system},
                    {"role": "user", "content": compiled_user},
                    {"role": "assistant", "content": resp.content},
                    {
                        "role": "user",
                        "content": (
                            f"[VERIFIED SKILL RESULT] `{skill_name}` executed cleanly and returned: {res!r}\n"
                            "Now emit ONLY the final JSON decision incorporating this exact computed value "
                            '(set "skill": null): {"thought": "...", "skill": null, "skill_input": {}, '
                            '"action": "<legal_action>", "action_args": {...}}'
                        ),
                    },
                ]
                try:
                    resp2 = self.backend.complete(
                        followup_msgs, temperature=0.05, max_tokens=256, json_mode=True
                    )
                    parsed2 = extract_json_object(resp2.content)
                    if parsed2.get("action"):
                        parsed["action"] = parsed2["action"]
                    if isinstance(parsed2.get("action_args"), dict):
                        parsed["action_args"] = parsed2["action_args"]
                    if parsed2.get("thought"):
                        thought = f"{thought} -> [Skill {skill_name}={res!r}] {parsed2['thought']}"
                except Exception:
                    pass

        action = str(parsed.get("action", "")).strip()
        action_args = parsed.get("action_args") if isinstance(parsed.get("action_args"), dict) else {}

        if is_probe and action in tried_actions:
            probe_alt = recommended_probe or self.planner.pick_untried_probe_action(legal_actions, tried_actions)
            if probe_alt and probe_alt in legal_actions:
                action = probe_alt
                thought = f"[Cold-Start Probe Override] Testing untried action '{action}'. {thought}"

        if legal_actions and action not in legal_actions:
            had_parse_err = True
            action = legal_actions[0]

        return thought, action, action_args, skill_name, skill_out, had_parse_err

    def _evolve_after_episode(
        self,
        trace: EpisodeTrace,
        ep_idx: int,
        *,
        enable_rollback: bool = True,
    ) -> None:
        policy = self.version_tree.current_config()

        try:
            refl_plan = self.meta_runtime.configure_reflection(
                trace.success,
                trace.total_reward,
                trace.malformed_outputs,
                self.model_tier.value,
                self._domain_episodes[trace.env_spec.domain],
            )
        except Exception:
            refl_plan = {
                "focus": "extract_reusable_skill_and_cross_domain_transfer",
                "allow_self_mod": policy.reflection_depth >= 2,
                "max_meta_rules": 3,
            }

        diagnosis, patch = self.reflector.reflect(
            trace=trace,
            policy=policy,
            backend=self.backend,
            existing_skills=self.skills.active_skill_names(),
            active_meta_code=self.meta_runtime.snapshot,
            reflection_plan=refl_plan,
        )
        trace.summary = diagnosis
        head_cid = self.version_tree.head_id

        # 1. Persist compressed episodic & causal reflection memories
        self.memory.add(
            MemoryKind.EPISODIC,
            f"[{trace.env_spec.env_id}] success={trace.success} reward={trace.total_reward:.2f}: {diagnosis}",
            domain_tag=trace.env_spec.domain,
            episode_index=ep_idx,
            source_commit=head_cid,
        )
        self.memory.add(
            MemoryKind.REFLECTION,
            diagnosis,
            domain_tag=trace.env_spec.domain,
            episode_index=ep_idx,
            source_commit=head_cid,
            initial_utility=0.65 if trace.success else 0.60,
        )

        # 2. Persist verified world rules & de-contextualized cross-domain meta-playbooks
        for w_rule in patch.new_world_rules:
            self.memory.add(
                MemoryKind.WORLD_RULE,
                w_rule,
                domain_tag=trace.env_spec.domain,
                tags=["world_rule", trace.env_spec.env_id],
                episode_index=ep_idx,
                source_commit=head_cid,
                initial_utility=0.75,
            )
        for m_rule in patch.new_meta_rules:
            self.memory.add(
                MemoryKind.META_PLAYBOOK,
                m_rule,
                domain_tag="*",
                tags=["cross_domain", "meta_playbook"],
                episode_index=ep_idx,
                source_commit=head_cid,
                initial_utility=0.72,
            )

        # 3. Verify & register candidate Python skills in isolated sandbox
        newly_registered: list[str] = []
        for sk in patch.candidate_skills:
            sk.created_commit = head_cid
            ok, _reason = self.skills.register(sk)
            if ok:
                newly_registered.append(sk.name)

        # 4. Sandbox-verify candidate code-level meta-component self-modifications
        verified_meta_map: dict[str, str] | None = None
        rewritten_meta_names: list[str] = []
        if patch.meta_code_patches:
            ok_meta, _meta_msg, staged_map = self.meta_runtime.verify_and_stage(patch.meta_code_patches)
            if ok_meta and staged_map != self.meta_runtime.snapshot:
                verified_meta_map = staged_map
                rewritten_meta_names = sorted(patch.meta_code_patches.keys())

        # 5. Pre-Commit Offline Historical Replay Regression Gate!
        has_risky_mutation = bool(patch.config_overrides or verified_meta_map is not None)
        next_cfg = policy.clone()
        for k, v in patch.config_overrides.items():
            if hasattr(next_cfg, k):
                setattr(next_cfg, k, v)

        if has_risky_mutation and self.enable_replay_gate and enable_rollback:
            cand_meta_rt = MetaModuleRuntime(sandbox=self.skills.sandbox)
            cand_meta_rt.activate_snapshot(verified_meta_map or self.meta_runtime.snapshot)
            gate_ok, _reg_rate, gate_reason = self.replay_gate.check_candidate(
                candidate_config=next_cfg,
                candidate_meta=cand_meta_rt,
                memory_store=self.memory,
                context_compiler=self.context_compiler,
                active_skills=self.skills.active_skills(),
                backend=self.backend,
                current_episode=ep_idx,
            )
            if not gate_ok:
                self.replay_rejections.append(gate_reason)
                self.memory.add(
                    MemoryKind.ANTI_PATTERN,
                    f"Pre-commit Replay Gate blocked self-modification: {gate_reason}",
                    domain_tag="*",
                    tags=["replay_gate_blocked", "self_mod_guard"],
                    episode_index=ep_idx,
                    source_commit=head_cid,
                    initial_utility=0.96,
                )
                # Drop the blocked risky overrides/meta-code while keeping verified new skills!
                next_cfg = policy.clone()
                verified_meta_map = None
                rewritten_meta_names = []
                patch.config_overrides = {}

        # 6. Commit (or fork competing Darwinian branch) into EvolutionGitTree
        if patch.config_overrides or newly_registered or verified_meta_map is not None:
            commit_parts: list[str] = []
            if rewritten_meta_names:
                commit_parts.append(f"meta_code({','.join(rewritten_meta_names)})")
            if newly_registered:
                commit_parts.append(f"+skills({','.join(newly_registered)})")
            if patch.config_overrides:
                commit_parts.append(f"cfg({','.join(patch.config_overrides.keys())})")
            msg = f"evolve({trace.env_spec.domain}): {' '.join(commit_parts)} | {diagnosis[:68]}"

            committed, _c_msg, _node = self.version_tree.commit(
                next_cfg,
                self.skills.active_skill_names(),
                episode_index=ep_idx,
                message=msg,
                new_meta_code=verified_meta_map,
            )
            if committed and verified_meta_map is not None:
                self.meta_runtime.activate_snapshot(self.version_tree.current_meta_code())
