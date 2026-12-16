"""Post-episode causal reflection, de-contextualized meta-playbook distillation, and meta-code synthesis.

Implements Topic 4.3 Dimension ② (Reflection) and Dimension ⑦ (Self-Modifying Learning Method):
- Runs the Harness's own active `reflection_workflow` meta-module to choose reflection focus.
- Proposes domain-specific `world_rules`, transferable `meta_playbooks`, executable `candidate_skill`s,
  bounded `config_overrides`, AND rewritten Python `meta_code_patches` (`memory_scorer`,
  `action_strategy`, `reflection_workflow`).
"""

from __future__ import annotations

import re
from typing import Any

from ..llm.client import LLMBackend, extract_json_object
from ..types import EpisodeTrace, HarnessPolicyConfig, PolicyPatch, SkillSpec
from .meta_components import META_COMPONENT_CONTRACTS


class CausalReflector:
    """Synthesizes memories, reusable skills, config patches, and meta-component code upgrades."""

    def reflect(
        self,
        trace: EpisodeTrace,
        policy: HarnessPolicyConfig,
        backend: LLMBackend,
        existing_skills: list[str],
        active_meta_code: dict[str, str],
        reflection_plan: dict[str, Any],
    ) -> tuple[str, PolicyPatch]:
        """Analyze an episode trajectory and produce a structured PolicyPatch."""
        steps_text = "\n".join(
            f"Step {s.step_index} (mode={s.strategy_mode}, probe={s.is_probe_step}): "
            f"obs='{s.observation[:140]}' -> action={s.action} args={s.action_args} "
            f"skill={s.skill_invoked} reward={s.reward:.2f} err={s.error}"
            for s in trace.steps[-10:]
        )

        focus = str(reflection_plan.get("focus", "extract_reusable_skill_and_cross_domain_transfer"))
        allow_self_mod = bool(reflection_plan.get("allow_self_mod", policy.reflection_depth >= 2))
        allow_self_mod = allow_self_mod and (policy.reflection_depth >= 2)
        max_meta_rules = int(reflection_plan.get("max_meta_rules", 3))

        schema_hint = (
            '{\n'
            '  "causal_diagnosis": "<1-2 sentence root cause of win/loss>",\n'
            '  "world_rules": ["<verified mechanic specific to this environment>"],\n'
            '  "meta_playbooks": ["<domain-agnostic principle transferable to unseen tasks/games>"],\n'
            '  "candidate_skill": null or {"name": "<fn>", "description": "<desc>", '
            '"signature": "(...)", "python_code": "def fn(...): ...", "test_code": "assert ..."},\n'
            '  "config_overrides": {} or {"system_directive": "...", "exploration_rate": 0.15},\n'
            '  "meta_code_patches": {} or {"memory_scorer": "def score_memory(...): ...", '
            '"action_strategy": "def select_strategy_mode(...): ...", '
            '"reflection_workflow": "def configure_reflection(...): ..."}\n'
            '}'
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are the Causal Reflector of an unattended Recursive Self-Improving Agent Harness. "
                    f"Active Reflection Workflow Focus: {focus}. IMPORTANT:\n"
                    "1. 'meta_playbooks' MUST be abstract, transferable strategies with NO specific game/task IDs.\n"
                    "2. 'world_rules' capture verified rules of the current environment.\n"
                    "3. You may propose 'candidate_skill' (pure Python + assert test_code), 'config_overrides', "
                    "or 'meta_code_patches' to rewrite the harness's own memory_scorer, action_strategy, or "
                    "reflection_workflow Python functions when beneficial.\n"
                    "Respond ONLY with valid JSON matching:\n" + schema_hint
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Environment: {trace.env_spec.env_id} (domain={trace.env_spec.domain})\n"
                    f"Outcome: success={trace.success}, total_reward={trace.total_reward:.3f}, "
                    f"malformed_outputs={trace.malformed_outputs}, tool_errors={trace.tool_errors}\n"
                    f"Current Policy: {policy.to_dict()}\n"
                    f"Active Meta-Modules:\n{active_meta_code}\n"
                    f"Existing Skills: {existing_skills}\n"
                    f"Steps:\n{steps_text}"
                ),
            },
        ]

        try:
            resp = backend.complete(messages, temperature=0.1, max_tokens=1100, json_mode=True)
            data = extract_json_object(resp.content)
        except Exception as exc:
            fallback_diag = (
                f"Episode ended with success={trace.success}, reward={trace.total_reward:.2f} "
                f"(reflection parse fallback: {exc})."
            )
            return fallback_diag, PolicyPatch(rationale=fallback_diag)

        diagnosis = str(data.get("causal_diagnosis") or f"Completed {trace.env_spec.env_id}.").strip()
        world_rules = [
            str(r).strip() for r in (data.get("world_rules") or []) if str(r).strip()
        ][:3]

        raw_meta = [
            str(m).strip() for m in (data.get("meta_playbooks") or []) if str(m).strip()
        ][:max_meta_rules]
        clean_meta = [self._decontextualize(m, trace.env_spec.env_id) for m in raw_meta]

        candidate_skills: list[SkillSpec] = []
        raw_skill = data.get("candidate_skill")
        if isinstance(raw_skill, dict) and raw_skill.get("name") and raw_skill.get("python_code"):
            candidate_skills.append(
                SkillSpec(
                    name=str(raw_skill["name"]).strip(),
                    description=str(raw_skill.get("description", "Synthesized helper skill")).strip(),
                    signature=str(raw_skill.get("signature", "(**kwargs)")).strip(),
                    python_code=str(raw_skill["python_code"]),
                    test_code=str(raw_skill.get("test_code", "")),
                    domain_tag=str(raw_skill.get("domain_tag", "*")),
                )
            )

        overrides: dict[str, Any] = {}
        meta_patches: dict[str, str] = {}
        if allow_self_mod:
            raw_overrides = data.get("config_overrides")
            if isinstance(raw_overrides, dict):
                allowed_keys = {
                    "system_directive",
                    "context_token_budget",
                    "exploration_rate",
                    "cold_start_probe_steps",
                    "max_memory_items",
                    "prefer_compiled_skills",
                }
                for k, v in raw_overrides.items():
                    if k in allowed_keys and v is not None:
                        overrides[k] = v

            raw_meta_patches = data.get("meta_code_patches")
            if isinstance(raw_meta_patches, dict):
                for comp_name, code_str in raw_meta_patches.items():
                    if comp_name in META_COMPONENT_CONTRACTS and isinstance(code_str, str) and code_str.strip():
                        meta_patches[comp_name] = code_str.strip() + "\n"

        patch = PolicyPatch(
            rationale=diagnosis,
            config_overrides=overrides,
            meta_code_patches=meta_patches,
            new_meta_rules=clean_meta,
            new_world_rules=world_rules,
            candidate_skills=candidate_skills,
        )
        return diagnosis, patch

    @staticmethod
    def _decontextualize(rule: str, env_id: str) -> str:
        """Strip specific environment IDs so meta-playbooks remain domain-agnostic."""
        if not env_id:
            return rule
        pattern = re.compile(re.escape(env_id), re.IGNORECASE)
        return pattern.sub("unfamiliar environments", rule)
