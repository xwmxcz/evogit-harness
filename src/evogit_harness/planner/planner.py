"""Hierarchical planner with UCB exploration decay and cold-start blind-rule probing.

Implements Topic 4.3 Dimension ④ (Planning & Decomposition) and Dimension ⑥
(Exploration & Learning):
- Automatically detects unfamiliar domains / unseen blind games (zero/few WORLD_RULEs)
  and schedules dedicated Cold-Start Probe steps at episode start.
- Decays random/exploratory action rate smoothly as domain familiarity & win rate grow.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from ..memory.store import HierarchicalMemoryStore
from ..types import EnvironmentSpec, HarnessPolicyConfig, MemoryKind


@dataclass
class EpisodePlan:
    """Multi-stage plan generated prior to running a task or game match."""

    domain: str
    is_cold_start: bool
    probe_steps: int
    effective_exploration_rate: float
    subgoals: list[str] = field(default_factory=list)

    def subgoal_for_step(self, step_index: int, max_steps: int) -> tuple[str, bool]:
        if step_index < self.probe_steps:
            return self.subgoals[0], True
        progress = (step_index - self.probe_steps) / max(1, max_steps - self.probe_steps)
        if progress < 0.70 or len(self.subgoals) < 3:
            return self.subgoals[min(1, len(self.subgoals) - 1)], False
        return self.subgoals[-1], False


class MultiScalePlanner:
    """Season-to-step hierarchical planner balancing exploration and exploitation."""

    def __init__(self) -> None:
        self._domain_visits: Counter[str] = Counter()
        self._env_visits: Counter[str] = Counter()

    def plan_episode(
        self,
        env_spec: EnvironmentSpec,
        memory_store: HierarchicalMemoryStore,
        policy: HarnessPolicyConfig,
    ) -> EpisodePlan:
        env_count = self._env_visits[env_spec.env_id]
        domain_count = self._domain_visits[env_spec.domain]
        known_world_rules = memory_store.count_by_kind(MemoryKind.WORLD_RULE, domain_tag=env_spec.domain)

        # Unseen game / unfamiliar task -> trigger Cold-Start Probe Protocol
        is_cold_start = env_count == 0 or known_world_rules == 0
        probe_steps = policy.cold_start_probe_steps if is_cold_start else 0

        # Smooth UCB-inspired decay of exploration as empirical knowledge accumulates
        effective_eps = round(
            policy.exploration_rate / math.sqrt(1.0 + 0.6 * domain_count + 0.5 * known_world_rules),
            4,
        )

        subgoals: list[str] = []
        if is_cold_start:
            subgoals.append(
                "Cold-Start Probe: safely test distinct legal actions to uncover hidden rules and reward signals."
            )
        else:
            subgoals.append("State Assessment: match current observation against verified world rules and skills.")

        subgoals.append(
            "Core Execution: apply verified skills and cross-domain playbooks while avoiding anti-patterns."
        )
        subgoals.append(
            "Verification & Closure: validate constraints/invariants before finalizing terminal actions."
        )

        self._env_visits[env_spec.env_id] += 1
        self._domain_visits[env_spec.domain] += 1
        return EpisodePlan(
            domain=env_spec.domain,
            is_cold_start=is_cold_start,
            probe_steps=probe_steps,
            effective_exploration_rate=effective_eps,
            subgoals=subgoals,
        )

    @staticmethod
    def pick_untried_probe_action(legal_actions: list[str], tried_actions: set[str]) -> str | None:
        """Select a deterministic untried non-destructive action during cold-start probing."""
        if not legal_actions:
            return None
        safe_keywords = ("inspect", "probe", "scan", "status", "check", "observe", "query", "scout")
        untried = [a for a in legal_actions if a not in tried_actions]
        if not untried:
            return None
        for act in untried:
            if any(k in act.lower() for k in safe_keywords):
                return act
        return untried[0]
