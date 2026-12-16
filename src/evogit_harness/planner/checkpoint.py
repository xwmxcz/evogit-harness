"""Durable Long-Horizon Checkpointing & Milestone Scratchpad (`CheckpointManager`).

Solves two failure modes on 20-50+ step General Long-Horizon Tasks:
1. Goal Amnesia: As older steps compress away, active subgoal milestones (`[x]`, `[>]`, `[ ]`)
   and pinned research/data findings remain persistently visible in the context compiler.
2. Mid-Task Interruption: Periodically snapshots full episode progress atomically to disk
   so interrupted long-horizon tasks resume from exact step `K` without restarting.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..types import ActionStep


@dataclass
class MilestoneItem:
    """Tracked subgoal milestone inside a long-horizon task."""

    milestone_id: str
    title: str
    status: str = "pending"  # pending | in_progress | done | blocked
    note: str = ""


@dataclass
class LongHorizonCheckpoint:
    """Serializable mid-episode snapshot supporting seamless step-K resumption."""

    episode_id: str
    env_id: str
    domain: str
    next_step_index: int = 0
    last_observation: str = ""
    legal_actions: list[str] = field(default_factory=list)
    total_reward: float = 0.0
    malformed_outputs: int = 0
    tool_errors: int = 0
    episode_success: bool = False
    completed: bool = False
    tried_actions: list[str] = field(default_factory=list)
    used_memory_ids: list[str] = field(default_factory=list)
    milestones: list[MilestoneItem] = field(default_factory=list)
    findings: dict[str, str] = field(default_factory=dict)
    steps: list[ActionStep] = field(default_factory=list)

    def update_milestone(self, milestone_id: str, title: str, status: str, note: str = "") -> None:
        valid_status = status if status in ("pending", "in_progress", "done", "blocked") else "in_progress"
        for m in self.milestones:
            if m.milestone_id == milestone_id or (title and m.title == title):
                if title:
                    m.title = title
                m.status = valid_status
                if note:
                    m.note = note[:200]
                return
        self.milestones.append(
            MilestoneItem(
                milestone_id=milestone_id or f"m{len(self.milestones) + 1}",
                title=title or milestone_id,
                status=valid_status,
                note=note[:200],
            )
        )

    def record_finding(self, key: str, value: str) -> None:
        clean_k = key.strip()[:64]
        if clean_k:
            self.findings[clean_k] = value.strip()[:400]
            # Bound scratchpad size to most recent 15 key findings
            while len(self.findings) > 15:
                oldest = next(iter(self.findings))
                self.findings.pop(oldest, None)

    def format_scratchpad(self) -> str:
        """Format compact milestone & pinned-findings digest for ContextBudgetCompiler."""
        if not self.milestones and not self.findings:
            return ""
        parts: list[str] = []
        if self.milestones:
            icons = {"done": "[x]", "in_progress": "[>]", "blocked": "[!]", "pending": "[ ]"}
            m_lines = [
                f"  {icons.get(m.status, '[ ]')} {m.milestone_id}: {m.title}"
                + (f" ({m.note})" if m.note else "")
                for m in self.milestones[:10]
            ]
            parts.append("Milestones:\n" + "\n".join(m_lines))
        if self.findings:
            f_lines = [f"  - {k}: {v}" for k, v in list(self.findings.items())[-10:]]
            parts.append("Pinned Findings:\n" + "\n".join(f_lines))
        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LongHorizonCheckpoint:
        payload = dict(data)
        payload["milestones"] = [MilestoneItem(**m) for m in payload.get("milestones", [])]
        payload["steps"] = [ActionStep(**s) for s in payload.get("steps", [])]
        return cls(**payload)


class CheckpointManager:
    """Atomic disk persistence manager for `LongHorizonCheckpoint` snapshots."""

    def __init__(self, checkpoint_dir: Path | None = None) -> None:
        self.checkpoint_dir = checkpoint_dir
        if self.checkpoint_dir:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, task_key: str) -> Path | None:
        if not self.checkpoint_dir:
            return None
        safe_name = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in task_key)
        return self.checkpoint_dir / f"ckpt_{safe_name}.json"

    def save(self, task_key: str, ckpt: LongHorizonCheckpoint) -> Path | None:
        target = self.path_for(task_key)
        if target is None:
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(ckpt.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)
        return target

    def load(self, task_key: str) -> LongHorizonCheckpoint | None:
        target = self.path_for(task_key)
        if target is None or not target.exists():
            return None
        raw = json.loads(target.read_text(encoding="utf-8"))
        return LongHorizonCheckpoint.from_dict(raw)
