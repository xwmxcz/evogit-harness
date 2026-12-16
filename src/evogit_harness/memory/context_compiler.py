"""Token-budgeted context compiler preventing long-horizon prompt bloat.

Implements Topic 4.3 Dimension ⑤ (Context Management):
Dynamically packs anti-patterns, verified world rules, cross-domain meta-playbooks,
active executable skills, and compressed rolling history within a strict token budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..types import ActionStep, EnvironmentSpec, HarnessPolicyConfig, MemoryItem, MemoryKind, SkillSpec
from .store import HierarchicalMemoryStore


def estimate_tokens(text: str) -> int:
    """Fast heuristic token estimator accurate across English, code, and Chinese."""
    if not text:
        return 0
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    non_ascii = len(text) - ascii_chars
    return max(1, int(ascii_chars / 3.8 + non_ascii * 0.75))


@dataclass
class CompiledContext:
    """Compiled prompt package and tracking metadata for credit assignment."""

    system_prompt: str
    user_prompt: str
    estimated_tokens: int
    retrieved_memory_ids: list[str] = field(default_factory=list)
    active_skill_names: list[str] = field(default_factory=list)


class ContextBudgetCompiler:
    """Assembles high-signal, strictly token-bounded prompts for every step."""

    def compile(
        self,
        *,
        env_spec: EnvironmentSpec,
        observation: str,
        legal_actions: list[str],
        history: list[ActionStep],
        policy: HarnessPolicyConfig,
        memory_store: HierarchicalMemoryStore,
        skills: list[SkillSpec],
        subgoal: str,
        is_probe_step: bool,
        current_episode: int,
        scorer_fn: Any = None,
        is_unseen_domain: bool = False,
        scratchpad_text: str = "",
    ) -> CompiledContext:
        budget = max(512, policy.context_token_budget)
        query = f"{env_spec.domain} {env_spec.description} {subgoal} {observation[:400]}"

        # 1. Always retrieve high-priority guardrails & environment rules first
        anti_patterns = memory_store.retrieve(
            query,
            domain_tag=env_spec.domain,
            current_episode=current_episode,
            kinds=[MemoryKind.ANTI_PATTERN],
            limit=2,
            scorer_fn=scorer_fn,
            is_unseen_domain=is_unseen_domain,
        )
        world_rules = memory_store.retrieve(
            query,
            domain_tag=env_spec.domain,
            current_episode=current_episode,
            kinds=[MemoryKind.WORLD_RULE],
            limit=max(2, policy.max_memory_items // 2),
            scorer_fn=scorer_fn,
            is_unseen_domain=is_unseen_domain,
        )
        playbooks = memory_store.retrieve(
            query,
            domain_tag=env_spec.domain,
            current_episode=current_episode,
            kinds=[MemoryKind.META_PLAYBOOK, MemoryKind.REFLECTION, MemoryKind.EPISODIC],
            limit=policy.max_memory_items,
            scorer_fn=scorer_fn,
            is_unseen_domain=is_unseen_domain,
        )

        # Deduplicate retrieved items while preserving priority order
        ordered_memories: list[MemoryItem] = []
        seen_ids: set[str] = set()
        for item in [*anti_patterns, *world_rules, *playbooks]:
            if item.memory_id not in seen_ids:
                seen_ids.add(item.memory_id)
                ordered_memories.append(item)

        # 2. Build invariant core sections (system directive + JSON contract)
        mode_note = (
            "MODE: COLD-START RULE PROBE. Prioritize safe exploratory actions that test "
            "unknown mechanics, state transitions, and reward triggers."
            if is_probe_step
            else f"MODE: GOAL EXECUTION. Active Subgoal: {subgoal}"
        )
        system_lines = [
            policy.system_directive,
            mode_note,
            (
                "OUTPUT CONTRACT: Respond with ONLY a valid JSON object:\n"
                '{"thought": "<brief reasoning>", "skill": "<verified_skill_name or null>", '
                '"skill_input": {"<arg>": <val>}, "action": "<one legal action>", "action_args": {}}\n'
                "TIP: When a Verified Executable Skill matches a calculation or rule check, set 'skill' and "
                "'skill_input'—the harness will execute it and feed its exact return value back to you!"
            ),
        ]
        system_prompt = "\n\n".join(system_lines)
        used_tokens = estimate_tokens(system_prompt)

        # 3. Current observation & legal actions (mandatory)
        obs_block = (
            f"## Environment: {env_spec.env_id} (domain={env_spec.domain})\n"
            f"Task/Rules: {env_spec.description}\n"
            f"Legal Actions: {legal_actions}\n"
            f"Current Observation:\n{observation}"
        )
        used_tokens += estimate_tokens(obs_block)

        # 4. Pack executable skills within 20% of remaining budget
        skill_lines: list[str] = []
        included_skills: list[str] = []
        for sk in skills:
            if not sk.active:
                continue
            line = f"- {sk.name}{sk.signature}: {sk.description} (reliability={sk.reliability:.0%})"
            cost = estimate_tokens(line)
            if used_tokens + cost <= int(budget * 0.85):
                skill_lines.append(line)
                included_skills.append(sk.name)
                used_tokens += cost

        # 5. Pack prioritized memories within remaining budget
        mem_lines: list[str] = []
        included_mem_ids: list[str] = []
        for mem in ordered_memories:
            line = f"- [{mem.kind.value.upper()}] {mem.content}"
            cost = estimate_tokens(line)
            if used_tokens + cost <= int(budget * 0.90):
                mem_lines.append(line)
                included_mem_ids.append(mem.memory_id)
                used_tokens += cost

        # 6. Inject durable Long-Horizon Milestone & Findings Scratchpad before rolling step history
        clean_scratch = ""
        if scratchpad_text.strip():
            cand_scratch = scratchpad_text.strip()[:1200]
            sc_cost = estimate_tokens(cand_scratch)
            if used_tokens + sc_cost <= int(budget * 0.94):
                clean_scratch = cand_scratch
                used_tokens += sc_cost

        # 7. Rolling history compression: keep last 3 steps detailed, older steps as compact 1-line digest
        history_block = self._compress_history(history, remaining_tokens=max(80, budget - used_tokens))
        used_tokens += estimate_tokens(history_block)

        user_sections = [obs_block]
        if skill_lines:
            user_sections.append("## Verified Executable Skills\n" + "\n".join(skill_lines))
        if mem_lines:
            user_sections.append("## Distilled Memory & Guardrails\n" + "\n".join(mem_lines))
        if clean_scratch:
            user_sections.append("## Long-Horizon Milestone & Findings Scratchpad\n" + clean_scratch)
        if history_block:
            user_sections.append("## Trajectory History\n" + history_block)

        user_prompt = "\n\n".join(user_sections)
        return CompiledContext(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            estimated_tokens=estimate_tokens(system_prompt) + estimate_tokens(user_prompt),
            retrieved_memory_ids=included_mem_ids,
            active_skill_names=included_skills,
        )

    @staticmethod
    def _compress_history(history: list[ActionStep], remaining_tokens: int) -> str:
        if not history:
            return ""
        recent = history[-3:]
        older = history[:-3]
        lines: list[str] = []

        if older:
            total_r = sum(s.reward for s in older)
            errs = sum(1 for s in older if s.error)
            actions_taken = ", ".join(s.action for s in older[-5:])
            digest = (
                f"[Compressed Steps 0..{len(older)-1}] cum_reward={total_r:.2f}, "
                f"errors={errs}, recent_actions=[{actions_taken}]"
            )
            if estimate_tokens(digest) <= remaining_tokens:
                lines.append(digest)
                remaining_tokens -= estimate_tokens(digest)

        for step in reversed(recent):
            obs_short = step.observation.replace("\n", " ")[:120]
            err_note = f" ERR={step.error}" if step.error else ""
            skill_note = f" skill={step.skill_invoked}->{step.skill_output}" if step.skill_invoked else ""
            entry = (
                f"[Step {step.step_index}] obs='{obs_short}' -> action={step.action}"
                f"{skill_note} reward={step.reward:.2f}{err_note}"
            )
            cost = estimate_tokens(entry)
            if cost <= remaining_tokens:
                lines.insert(1 if older and lines else 0, entry)
                remaining_tokens -= cost
        return "\n".join(lines)
