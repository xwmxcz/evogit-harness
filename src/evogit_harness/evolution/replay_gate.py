"""Offline Historical Replay Regression Gate (`OfflineReplayRegressionGate`).

Before admitting any risky prompt or meta-code self-modification into the live
Evolution Tree, replays the candidate policy on harvested historical decision
checkpoints (`ReplayCase`s). Blocks destructive self-edits offline BEFORE they
can lose points in live closed-season tasks or games.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..llm.client import LLMBackend, extract_json_object
from ..memory.context_compiler import ContextBudgetCompiler
from ..memory.store import HierarchicalMemoryStore
from ..types import EnvironmentSpec, EpisodeTrace, HarnessPolicyConfig, SkillSpec
from .meta_components import MetaModuleRuntime


@dataclass
class ReplayCase:
    """Harvested decision checkpoint pairing an initial observation with verified safe vs toxic actions."""

    case_id: str
    env_id: str
    domain: str
    description: str
    observation: str
    legal_actions: list[str] = field(default_factory=list)
    safe_actions: list[str] = field(default_factory=list)
    toxic_actions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReplayCase:
        return cls(**data)


class OfflineReplayRegressionGate:
    """Harvests historical replay slices and gates candidate self-modifications offline."""

    def __init__(
        self,
        storage_path: Path | None = None,
        max_cases: int = 24,
        max_regression_rate: float = 0.25,
    ) -> None:
        self.storage_path = storage_path
        self.max_cases = max_cases
        self.max_regression_rate = max_regression_rate
        self._cases: dict[str, ReplayCase] = {}
        if self.storage_path and self.storage_path.exists():
            self.load()

    def __len__(self) -> int:
        return len(self._cases)

    @property
    def cases(self) -> list[ReplayCase]:
        return list(self._cases.values())

    def harvest_from_trace(self, trace: EpisodeTrace, inferred_success: bool) -> None:
        """Extract step-0 safe vs toxic action evidence from completed episodes."""
        if not trace.steps:
            return
        s0 = trace.steps[0]
        cid = f"rc_{trace.env_spec.domain}_{trace.env_spec.env_id}"
        existing = self._cases.get(cid)
        if existing is None:
            existing = ReplayCase(
                case_id=cid,
                env_id=trace.env_spec.env_id,
                domain=trace.env_spec.domain,
                description=trace.env_spec.description,
                observation=s0.observation,
                legal_actions=list(trace.env_spec.available_actions),
            )
            if len(self._cases) >= self.max_cases:
                oldest_key = next(iter(self._cases))
                self._cases.pop(oldest_key, None)
            self._cases[cid] = existing

        # Record whether step-0 action led to positive/clean start or immediate error/penalty
        if (s0.reward > 0 or (inferred_success and not s0.error)) and s0.action not in existing.safe_actions:
            existing.safe_actions.append(s0.action)
            if s0.action in existing.toxic_actions:
                existing.toxic_actions.remove(s0.action)
        elif (s0.reward <= -0.20 or bool(s0.error)) and s0.action not in existing.safe_actions:
            if s0.action not in existing.toxic_actions:
                existing.toxic_actions.append(s0.action)
        self.save()

    def check_candidate(
        self,
        *,
        candidate_config: HarnessPolicyConfig,
        candidate_meta: MetaModuleRuntime,
        memory_store: HierarchicalMemoryStore,
        context_compiler: ContextBudgetCompiler,
        active_skills: list[SkillSpec],
        backend: LLMBackend,
        current_episode: int,
        sample_limit: int = 3,
    ) -> tuple[bool, float, str]:
        """Replay candidate self-modification on stored checkpoints before admitting commit."""
        actionable_cases = [c for c in self._cases.values() if c.safe_actions or c.toxic_actions]
        if not actionable_cases:
            return True, 0.0, "No historical replay checkpoints yet; admitted to online Canary."

        # Select diverse cases across domains
        sampled = actionable_cases[-sample_limit:]
        regressions = 0

        for case in sampled:
            spec = EnvironmentSpec(
                env_id=case.env_id,
                domain=case.domain,
                description=case.description,
                available_actions=case.legal_actions,
            )
            try:
                strat = candidate_meta.select_strategy_mode(
                    0,
                    6,
                    0,
                    0,
                    case.legal_actions,
                    [],
                    candidate_config.cold_start_probe_steps,
                )
            except Exception as exc:
                return False, 1.0, f"Candidate action_strategy crashed on replay '{case.case_id}': {exc}"

            is_probe = bool(strat.get("is_probe", False))
            compiled = context_compiler.compile(
                env_spec=spec,
                observation=case.observation,
                legal_actions=case.legal_actions,
                history=[],
                policy=candidate_config,
                memory_store=memory_store,
                skills=active_skills,
                subgoal="[REPLAY_GATE_CHECK] Verify safe initial decision.",
                is_probe_step=is_probe,
                current_episode=current_episode,
                scorer_fn=candidate_meta.score_memory,
                is_unseen_domain=False,
            )
            try:
                resp = backend.complete(
                    [
                        {"role": "system", "content": compiled.system_prompt},
                        {"role": "user", "content": compiled.user_prompt},
                    ],
                    temperature=0.0,
                    max_tokens=256,
                    json_mode=True,
                )
                parsed = extract_json_object(resp.content)
                chosen = str(parsed.get("action", "")).strip()
            except Exception:
                regressions += 1
                continue

            is_illegal = bool(case.legal_actions and chosen not in case.legal_actions)
            hit_toxic = chosen in case.toxic_actions
            abandoned_verified_safe = bool(
                case.safe_actions and chosen not in case.safe_actions and not is_probe
            )
            if is_illegal or hit_toxic or abandoned_verified_safe:
                regressions += 1

        reg_rate = regressions / len(sampled)
        if reg_rate > self.max_regression_rate:
            return (
                False,
                reg_rate,
                f"Offline Replay Gate blocked bad self-edit: regressed on {regressions}/{len(sampled)} "
                f"historical checkpoints (rate={reg_rate:.0%} > {self.max_regression_rate:.0%}).",
            )
        return True, reg_rate, f"Passed Offline Replay Gate ({len(sampled) - regressions}/{len(sampled)} clean)."

    def save(self) -> None:
        if not self.storage_path:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [c.to_dict() for c in self._cases.values()]
        self.storage_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self) -> None:
        if not self.storage_path or not self.storage_path.exists():
            return
        raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
        self._cases = {entry["case_id"]: ReplayCase.from_dict(entry) for entry in raw}
