"""Git-like transactional self-modification version tree with Canary Auto-Rollback.

Implements Topic 4.3 Dimension ⑦ (Self-Modification & Degradation Rollback):
- Every prompt/config/skill self-modification creates an immutable commit node.
- Regression gate blocks out-of-bounds edits, bloated directives, and known bad hashes.
- Sliding-window Canary monitor compares live performance & malformed-output spikes
  against the stable parent commit and automatically reverts degrading patches.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..types import EvolutionCommit, HarnessPolicyConfig


class EvolutionGitTree:
    """Version control engine for agent self-modification and automatic rollback."""

    def __init__(
        self,
        initial_config: HarnessPolicyConfig,
        storage_path: Path | None = None,
        canary_window: int = 2,
        degradation_margin: float = 0.15,
    ) -> None:
        self.storage_path = storage_path
        self.canary_window = canary_window
        self.degradation_margin = degradation_margin
        self._commits: dict[str, EvolutionCommit] = {}
        self._order: list[str] = []
        self._blacklisted_hashes: set[str] = set()
        self.head_id: str = ""

        if self.storage_path and self.storage_path.exists():
            self.load()
        if not self.head_id:
            root = self._make_commit(
                parent_id=None,
                episode_index=0,
                message="init: calibrated clean baseline harness configuration",
                config=initial_config,
                active_skills=[],
            )
            self._commits[root.commit_id] = root
            self._order.append(root.commit_id)
            self.head_id = root.commit_id
            self.save()

    @property
    def head(self) -> EvolutionCommit:
        return self._commits[self.head_id]

    @property
    def commits(self) -> list[EvolutionCommit]:
        return [self._commits[cid] for cid in self._order]

    def current_config(self) -> HarnessPolicyConfig:
        return HarnessPolicyConfig.from_dict(self.head.config_snapshot)

    def validate_candidate(
        self,
        candidate: HarnessPolicyConfig,
        active_skills: list[str],
    ) -> tuple[bool, str]:
        """Static regression gate preventing prompt bloat and repeat failures."""
        directive = candidate.system_directive.strip()
        if len(directive) < 16:
            return False, "Directive too short (<16 chars)."
        if len(directive) > 1200:
            return False, "Directive exceeds 1200 chars (prompt bloat guard)."
        if not (512 <= candidate.context_token_budget <= 16384):
            return False, f"Invalid context_token_budget={candidate.context_token_budget}."
        if not (0.0 <= candidate.exploration_rate <= 0.60):
            return False, f"Invalid exploration_rate={candidate.exploration_rate}."
        if not (0 <= candidate.cold_start_probe_steps <= 6):
            return False, f"Invalid cold_start_probe_steps={candidate.cold_start_probe_steps}."

        fp = self._fingerprint(candidate, active_skills)
        if fp in self._blacklisted_hashes:
            return False, "Configuration matches a previously rolled-back anti-pattern."
        return True, "ok"

    def commit(
        self,
        new_config: HarnessPolicyConfig,
        active_skills: list[str],
        *,
        episode_index: int,
        message: str,
    ) -> tuple[bool, str, EvolutionCommit]:
        """Validate and commit a new harness configuration snapshot."""
        ok, reason = self.validate_candidate(new_config, active_skills)
        if not ok:
            return False, reason, self.head

        # Skip no-op commits
        if (
            new_config.to_dict() == self.head.config_snapshot
            and sorted(active_skills) == sorted(self.head.active_skills)
        ):
            return False, "No-op modification skipped.", self.head

        parent = self.head
        if parent.status == "ACTIVE":
            parent.status = "SUPERSEDED"

        node = self._make_commit(
            parent_id=parent.commit_id,
            episode_index=episode_index,
            message=message,
            config=new_config,
            active_skills=sorted(active_skills),
        )
        self._commits[node.commit_id] = node
        self._order.append(node.commit_id)
        self.head_id = node.commit_id
        self.save()
        return True, "committed", node

    def record_outcome_and_check_canary(
        self,
        reward: float,
        malformed_outputs: int,
        *,
        enable_rollback: bool = True,
    ) -> tuple[bool, EvolutionCommit | None, str]:
        """Record episode metrics on HEAD and automatically revert if Canary fails."""
        head = self.head
        head.window_rewards.append(round(reward, 4))
        head.window_errors.append(int(malformed_outputs))

        if not enable_rollback or head.parent_id is None:
            self.save()
            return False, None, ""

        parent = self._commits.get(head.parent_id)
        if parent is None:
            self.save()
            return False, None, ""

        rollback_reason = ""
        parent_err_baseline = parent.mean_errors if parent.window_errors else 0.0

        # Trigger 1: Hard structural regression (e.g. broken JSON / format crash spike)
        if malformed_outputs >= 2 and malformed_outputs > parent_err_baseline + 1.0:
            rollback_reason = (
                f"Canary structural fault: malformed_outputs={malformed_outputs} "
                f"(parent_baseline={parent_err_baseline:.2f})"
            )

        # Trigger 2: Sliding-window reward degradation vs parent baseline
        elif (
            len(head.window_rewards) >= self.canary_window
            and len(parent.window_rewards) >= 1
            and head.mean_reward < parent.mean_reward - self.degradation_margin
        ):
            rollback_reason = (
                f"Canary reward regression: head_mean={head.mean_reward:.3f} < "
                f"parent_mean={parent.mean_reward:.3f} - margin({self.degradation_margin:.2f})"
            )

        if not rollback_reason:
            self.save()
            return False, None, ""

        # Execute transactional rollback to stable parent
        failed_commit = head
        failed_commit.status = "ROLLED_BACK"
        failed_commit.rollback_reason = rollback_reason
        bad_cfg = HarnessPolicyConfig.from_dict(failed_commit.config_snapshot)
        self._blacklisted_hashes.add(self._fingerprint(bad_cfg, failed_commit.active_skills))

        parent.status = "ACTIVE"
        self.head_id = parent.commit_id
        self.save()
        return True, failed_commit, rollback_reason

    def format_log(self) -> str:
        """Render readable Git-style evolution & rollback audit log."""
        lines: list[str] = []
        for cid in reversed(self._order):
            c = self._commits[cid]
            head_marker = " (HEAD)" if cid == self.head_id else ""
            symbol = "*" if c.status == "ACTIVE" else ("x" if c.status == "ROLLED_BACK" else "o")
            lines.append(
                f"{symbol} {c.commit_id}{head_marker} [{c.status}] ep={c.episode_index} "
                f"mean_reward={c.mean_reward:.3f} n={len(c.window_rewards)} skills={len(c.active_skills)}"
            )
            lines.append(f"    msg: {c.message}")
            if c.rollback_reason:
                lines.append(f"    revert: {c.rollback_reason}")
        return "\n".join(lines)

    def _make_commit(
        self,
        *,
        parent_id: str | None,
        episode_index: int,
        message: str,
        config: HarnessPolicyConfig,
        active_skills: list[str],
    ) -> EvolutionCommit:
        seq = len(self._order)
        fp = self._fingerprint(config, active_skills)[:6]
        cid = f"c{seq:03d}_{fp}"
        return EvolutionCommit(
            commit_id=cid,
            parent_id=parent_id,
            episode_index=episode_index,
            message=message,
            config_snapshot=config.to_dict(),
            active_skills=list(active_skills),
            status="ACTIVE",
        )

    @staticmethod
    def _fingerprint(config: HarnessPolicyConfig, active_skills: list[str]) -> str:
        raw = json.dumps({"cfg": config.to_dict(), "skills": sorted(active_skills)}, sort_keys=True)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def save(self) -> None:
        if not self.storage_path:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "head_id": self.head_id,
            "order": self._order,
            "blacklisted_hashes": sorted(self._blacklisted_hashes),
            "commits": {cid: c.to_dict() for cid, c in self._commits.items()},
        }
        self.storage_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self) -> None:
        if not self.storage_path or not self.storage_path.exists():
            return
        raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
        self.head_id = raw["head_id"]
        self._order = list(raw["order"])
        self._blacklisted_hashes = set(raw.get("blacklisted_hashes", []))
        self._commits = {
            cid: EvolutionCommit.from_dict(cdata) for cid, cdata in raw["commits"].items()
        }
