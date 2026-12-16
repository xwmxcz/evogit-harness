"""Periodic Offline 'Sleep Memory Consolidation' engine.

Every N episodes, contrasts recent winning vs. failing trajectories, merges redundant
or conflicting rules into higher-order domain-agnostic META_PLAYBOOK principles,
tags canonical cross-domain concepts, and prunes low-signal memory clutter.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..llm.client import LLMBackend, extract_json_object
from ..types import EpisodeTrace, MemoryKind
from .embeddings import extract_concept_tags
from .store import HierarchicalMemoryStore


@dataclass
class SleepConsolidationReport:
    """Summary emitted after an unattended sleep memory consolidation cycle."""

    episode_index: int
    synthesized_playbooks: list[str] = field(default_factory=list)
    pruned_ids: list[str] = field(default_factory=list)
    merged_count: int = 0


class SleepMemoryConsolidator:
    """Runs periodic contrastive memory distillation and conflict pruning."""

    def __init__(self, sleep_interval: int = 4) -> None:
        self.sleep_interval = max(2, sleep_interval)

    def should_sleep(self, episode_index: int) -> bool:
        return episode_index > 0 and (episode_index % self.sleep_interval == 0)

    def consolidate(
        self,
        *,
        memory_store: HierarchicalMemoryStore,
        recent_traces: list[EpisodeTrace],
        backend: LLMBackend,
        episode_index: int,
        current_commit: str,
    ) -> SleepConsolidationReport:
        report = SleepConsolidationReport(episode_index=episode_index)
        if not recent_traces:
            return report

        wins = [t for t in recent_traces[-8:] if t.success]
        losses = [t for t in recent_traces[-8:] if not t.success]

        existing_playbooks = [
            it for it in memory_store.items if it.kind in (MemoryKind.META_PLAYBOOK, MemoryKind.REFLECTION)
        ]
        pb_text = "\n".join(
            f"- id={it.memory_id} [utility={it.utility_score:.2f}]: {it.content}"
            for it in existing_playbooks[:12]
        )
        win_text = "\n".join(
            f"- WIN [{t.env_spec.domain}] reward={t.total_reward:.2f}: actions={[s.action for s in t.steps]}"
            for t in wins[:4]
        ) or "(none)"
        loss_text = "\n".join(
            f"- LOSS [{t.env_spec.domain}] reward={t.total_reward:.2f}: actions={[s.action for s in t.steps]} summary={t.summary[:90]}"
            for t in losses[:4]
        ) or "(none)"

        messages = [
            {
                "role": "system",
                "content": (
                    "You are the Sleep Memory Consolidator of a Long-Horizon RSI Agent. "
                    "Compare recent WINS vs LOSSES across domains and audit existing playbooks:\n"
                    "1. Distill 1-2 universal, domain-free meta-playbooks capturing the causal contrast.\n"
                    "2. Identify obsolete, noisy, or contradictory memory IDs to prune (never prune anti_pattern).\n"
                    'Respond ONLY with JSON: {"consolidated_playbooks": ["..."], '
                    '"concept_tags": ["probe_before_commit", ...], "prune_memory_ids": ["mem_..."]}'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Recent Winning Trajectories:\n{win_text}\n\n"
                    f"Recent Failing Trajectories:\n{loss_text}\n\n"
                    f"Existing Playbooks & Reflections:\n{pb_text or '(empty)'}"
                ),
            },
        ]

        try:
            resp = backend.complete(messages, temperature=0.1, max_tokens=512, json_mode=True)
            parsed = extract_json_object(resp.content)
        except Exception:
            # Deterministic offline consolidation fallback (prunes bottom low-utility reflections)
            report.merged_count = memory_store.consolidate_and_prune(current_episode=episode_index)
            return report

        raw_tags = [str(t).strip() for t in (parsed.get("concept_tags") or []) if str(t).strip()]
        for rule in (parsed.get("consolidated_playbooks") or [])[:2]:
            clean = str(rule).strip()
            if len(clean) >= 12:
                auto_tags = sorted(set(raw_tags) | set(extract_concept_tags(clean)) | {"sleep_consolidated"})
                memory_store.add(
                    MemoryKind.META_PLAYBOOK,
                    clean,
                    domain_tag="*",
                    tags=auto_tags,
                    episode_index=episode_index,
                    source_commit=current_commit,
                    initial_utility=0.80,
                )
                report.synthesized_playbooks.append(clean)

        for pid in (parsed.get("prune_memory_ids") or [])[:4]:
            pid_str = str(pid).strip()
            if memory_store.remove_if_prunable(pid_str):
                report.pruned_ids.append(pid_str)

        report.merged_count = memory_store.consolidate_and_prune(current_episode=episode_index)
        return report
