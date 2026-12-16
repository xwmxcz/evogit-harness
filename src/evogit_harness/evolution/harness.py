"""Unified Long-Horizon Recursive Self-Improving Agent Harness runtime.

EvoGitHarness ties together all 7 official evolution dimensions of AIHT 2027 Topic 4.3:
① Hierarchical Memory  ② Causal Reflection  ③ Self-Growing Skill Library
④ Multi-Scale Planning ⑤ Context Budget Compiler ⑥ Cold-Start Exploration
⑦ Git-like Self-Modification with Canary Auto-Rollback
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..llm.client import LLMBackend, extract_json_object
from ..llm.scale_adapter import CalibrationReport, ScaleAwareAdapter
from ..memory.context_compiler import ContextBudgetCompiler
from ..memory.store import HierarchicalMemoryStore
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
from .reflector import CausalReflector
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
    """Unified environment interface spanning general tasks and AGX multiplayer games."""

    spec: EnvironmentSpec

    def reset(self) -> tuple[str, list[str]]: ...

    def step(self, action: str, action_args: dict[str, Any]) -> StepOutcome: ...


class EvoGitHarness:
    """Persistent, domain-agnostic RSI Agent Harness."""

    def __init__(
        self,
        backend: LLMBackend,
        state_dir: Path | None = None,
        *,
        canary_window: int = 2,
        degradation_margin: float = 0.15,
    ) -> None:
        self.backend = backend
        self.state_dir = state_dir
        if self.state_dir:
            self.state_dir.mkdir(parents=True, exist_ok=True)

        self.scale_adapter = ScaleAwareAdapter()
        self.calibration: CalibrationReport
        initial_cfg: HarnessPolicyConfig
        self.calibration, initial_cfg = self.scale_adapter.calibrate(self.backend)

        mem_path = self.state_dir / "memory.json" if self.state_dir else None
        skill_path = self.state_dir / "skills.json" if self.state_dir else None
        tree_path = self.state_dir / "evolution_tree.json" if self.state_dir else None

        self.memory = HierarchicalMemoryStore(storage_path=mem_path)
        self.skills = SelfGrowingSkillLibrary(storage_path=skill_path)
        self.version_tree = EvolutionGitTree(
            initial_config=initial_cfg,
            storage_path=tree_path,
            canary_window=canary_window,
            degradation_margin=degradation_margin,
        )
        self.context_compiler = ContextBudgetCompiler()
        self.planner = MultiScalePlanner()
        self.reflector = CausalReflector()
        self.episode_counter: int = sum(len(c.window_rewards) for c in self.version_tree.commits)

    @property
    def model_tier(self) -> ModelTier:
        return self.calibration.tier

    def audit_clean_initial_state(self) -> tuple[bool, str]:
        """Verify Topic 4.3 fairness compliance: zero preloaded memories or hardcoded skills."""
        if len(self.memory) != 0:
            return False, f"Initial memory store is non-empty ({len(self.memory)} items)."
        if len(self.skills) != 0:
            return False, f"Initial skill library is non-empty ({len(self.skills)} skills)."
        if len(self.version_tree.commits) != 1:
            return False, "Version tree contains pre-baked evolution commits."
        return True, "Clean compliant initial state verified."

    def run_episode(
        self,
        env: EnvironmentSession,
        *,
        max_steps: int = 12,
        enable_rsi: bool = True,
        enable_rollback: bool = True,
    ) -> EpisodeTrace:
        """Execute one task or game match and run post-episode RSI evolution."""
        self.episode_counter += 1
        ep_idx = self.episode_counter
        t0 = time.perf_counter()

        policy = self.version_tree.current_config()
        plan = self.planner.plan_episode(env.spec, self.memory, policy)
        obs, legal_actions = env.reset()
        if not legal_actions:
            legal_actions = list(env.spec.available_actions)

        steps: list[ActionStep] = []
        used_memory_ids: set[str] = set()
        tried_actions: set[str] = set()
        total_reward = 0.0
        malformed_count = 0
        episode_success = False

        for step_idx in range(max_steps):
            subgoal, is_probe = plan.subgoal_for_step(step_idx, max_steps)
            active_skills = self.skills.active_skills(domain_tag=env.spec.domain)

            compiled = self.context_compiler.compile(
                env_spec=env.spec,
                observation=obs,
                legal_actions=legal_actions,
                history=steps,
                policy=policy,
                memory_store=self.memory,
                skills=active_skills,
                subgoal=subgoal,
                is_probe_step=is_probe,
                current_episode=ep_idx,
            )
            used_memory_ids.update(compiled.retrieved_memory_ids)

            thought, action, action_args, skill_name, skill_out, had_parse_err = self._decide_step(
                compiled_system=compiled.system_prompt,
                compiled_user=compiled.user_prompt,
                legal_actions=legal_actions,
                tried_actions=tried_actions,
                is_probe=is_probe,
            )
            if had_parse_err:
                malformed_count += 1

            tried_actions.add(action)
            outcome = env.step(action, action_args)
            total_reward += outcome.reward
            episode_success = episode_success or outcome.success

            steps.append(
                ActionStep(
                    step_index=step_idx,
                    observation=obs,
                    thought=thought,
                    action=action,
                    action_args=action_args,
                    skill_invoked=skill_name,
                    skill_output=skill_out,
                    reward=outcome.reward,
                    error="malformed_llm_json" if had_parse_err else outcome.info.get("error"),
                    is_probe_step=is_probe,
                )
            )

            obs = outcome.observation
            if outcome.legal_actions:
                legal_actions = outcome.legal_actions
            if outcome.done:
                break

        elapsed = time.perf_counter() - t0
        trace = EpisodeTrace(
            episode_id=f"ep_{ep_idx:04d}_{env.spec.env_id}",
            env_spec=env.spec,
            commit_id=self.version_tree.head_id,
            model_tier=self.model_tier,
            steps=steps,
            total_reward=round(total_reward, 4),
            success=episode_success,
            malformed_outputs=malformed_count,
            elapsed_sec=round(elapsed, 4),
        )

        # Credit assignment on retrieved memories
        self.memory.update_utility(
            list(used_memory_ids),
            episode_success=episode_success,
            reward_delta=total_reward,
        )

        # Canary auto-rollback check on current HEAD commit
        rolled_back, failed_commit, reason = self.version_tree.record_outcome_and_check_canary(
            reward=total_reward,
            malformed_outputs=malformed_count,
            enable_rollback=enable_rollback and enable_rsi,
        )
        if rolled_back and failed_commit is not None:
            self.skills.sync_active_set(self.version_tree.head.active_skills)
            self.memory.add(
                MemoryKind.ANTI_PATTERN,
                f"Avoid rolled-back modification '{failed_commit.message}': {reason}",
                domain_tag="*",
                tags=["rollback", "self_mod_guard"],
                episode_index=ep_idx,
                source_commit=failed_commit.commit_id,
                initial_utility=0.95,
            )
            trace.summary = f"Canary Rollback triggered -> reverted {failed_commit.commit_id} ({reason})"
            return trace

        if enable_rsi:
            self._evolve_after_episode(trace, ep_idx)

        return trace

    def _decide_step(
        self,
        *,
        compiled_system: str,
        compiled_user: str,
        legal_actions: list[str],
        tried_actions: set[str],
        is_probe: bool,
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
                fallback = self.planner.pick_untried_probe_action(legal_actions, tried_actions) or (
                    legal_actions[0] if legal_actions else "noop"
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

            # Allow skill calculation to inform action_args if requested
            if ok and isinstance(res, dict) and "recommended_action" in res:
                cand_act = str(res["recommended_action"])
                if not legal_actions or cand_act in legal_actions:
                    parsed["action"] = cand_act
                if isinstance(res.get("action_args"), dict):
                    parsed["action_args"] = res["action_args"]

        action = str(parsed.get("action", "")).strip()
        action_args = parsed.get("action_args") if isinstance(parsed.get("action_args"), dict) else {}

        # Cold-start probe override when model repeats already-probed actions
        if is_probe and action in tried_actions:
            probe_alt = self.planner.pick_untried_probe_action(legal_actions, tried_actions)
            if probe_alt:
                action = probe_alt
                thought = f"[Cold-Start Probe Override] Testing untried action '{action}'. {thought}"

        # Enforce legal action mask safety
        if legal_actions and action not in legal_actions:
            had_parse_err = True
            action = legal_actions[0]

        return thought, action, action_args, skill_name, skill_out, had_parse_err

    def _evolve_after_episode(self, trace: EpisodeTrace, ep_idx: int) -> None:
        policy = self.version_tree.current_config()
        diagnosis, patch = self.reflector.reflect(
            trace=trace,
            policy=policy,
            backend=self.backend,
            existing_skills=self.skills.active_skill_names(),
        )
        trace.summary = diagnosis
        head_cid = self.version_tree.head_id

        # 1. Persist compressed episodic & reflection memories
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

        # 4. Commit any policy or skill evolution into EvolutionGitTree
        if patch.config_overrides or newly_registered:
            next_cfg = policy.clone()
            for k, v in patch.config_overrides.items():
                if hasattr(next_cfg, k):
                    setattr(next_cfg, k, v)

            commit_parts: list[str] = []
            if newly_registered:
                commit_parts.append(f"+skills({','.join(newly_registered)})")
            if patch.config_overrides:
                commit_parts.append(f"cfg({','.join(patch.config_overrides.keys())})")
            msg = f"evolve({trace.env_spec.domain}): {' '.join(commit_parts)} | {diagnosis[:72]}"

            self.version_tree.commit(
                next_cfg,
                self.skills.active_skill_names(),
                episode_index=ep_idx,
                message=msg,
            )
