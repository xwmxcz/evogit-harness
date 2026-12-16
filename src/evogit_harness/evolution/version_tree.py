"""Git-like transactional self-modification version tree with Objective Canary Auto-Rollback.

Implements Topic 4.3 Dimension ⑦ (Self-Modification & Autonomous Degradation Rollback):
- Versions prompts/budgets (`config_snapshot`), synthesized skills (`active_skills`),
  AND the Harness's own Python meta-modules (`meta_code_snapshot`: memory_scorer,
  action_strategy, reflection_workflow) with unified Git diffs (`code_diff`).
- 100% autonomous Canary monitor driven strictly by objective environment signals
  (reward moving window + malformed/tool fault spikes) with zero human intervention.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..types import EvolutionCommit, HarnessPolicyConfig
from .meta_components import compute_meta_diff, default_meta_code_snapshot


class EvolutionGitTree:
    """Version control engine for prompt, skill, and meta-component code evolution."""

    def __init__(
        self,
        initial_config: HarnessPolicyConfig,
        initial_meta_code: dict[str, str] | None = None,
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
        self._domain_rewards: dict[str, list[float]] = {}
        self.head_id: str = ""

        if self.storage_path and self.storage_path.exists():
            self.load()
        if not self.head_id:
            meta_init = initial_meta_code or default_meta_code_snapshot()
            root = self._make_commit(
                parent_id=None,
                episode_index=0,
                message="init: calibrated clean baseline harness & meta-modules",
                config=initial_config,
                active_skills=[],
                meta_code=meta_init,
                modified_components=[],
                code_diff="",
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

    def current_meta_code(self) -> dict[str, str]:
        snap = default_meta_code_snapshot()
        snap.update(self.head.meta_code_snapshot or {})
        return snap

    def validate_candidate(
        self,
        candidate: HarnessPolicyConfig,
        active_skills: list[str],
        meta_code: dict[str, str] | None = None,
    ) -> tuple[bool, str]:
        """Static regression gate preventing prompt bloat and blacklisted bad commits."""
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

        effective_meta = meta_code if meta_code is not None else self.current_meta_code()
        fp = self._fingerprint(candidate, active_skills, effective_meta)
        if fp in self._blacklisted_hashes:
            return False, "Candidate state matches a previously rolled-back anti-pattern."
        return True, "ok"

    def commit(
        self,
        new_config: HarnessPolicyConfig,
        active_skills: list[str],
        *,
        episode_index: int,
        message: str,
        new_meta_code: dict[str, str] | None = None,
    ) -> tuple[bool, str, EvolutionCommit]:
        """Validate and commit a new harness config, skill set, and/or rewritten meta-code."""
        prev_meta = self.current_meta_code()
        merged_meta = dict(prev_meta)
        if new_meta_code:
            merged_meta.update(new_meta_code)

        ok, reason = self.validate_candidate(new_config, active_skills, merged_meta)
        if not ok:
            return False, reason, self.head

        if (
            new_config.to_dict() == self.head.config_snapshot
            and sorted(active_skills) == sorted(self.head.active_skills)
            and merged_meta == prev_meta
        ):
            return False, "No-op modification skipped.", self.head

        modified_comps = [k for k in merged_meta if merged_meta.get(k) != prev_meta.get(k)]
        if new_config.to_dict() != self.head.config_snapshot:
            modified_comps.append("policy_config")
        if sorted(active_skills) != sorted(self.head.active_skills):
            modified_comps.append("skill_library")

        diff_text = compute_meta_diff(
            old_cfg=self.head.config_snapshot,
            new_cfg=new_config.to_dict(),
            old_meta=prev_meta,
            new_meta=merged_meta,
        )

        parent = self.head
        if parent.status == "ACTIVE":
            parent.status = "SUPERSEDED"

        node = self._make_commit(
            parent_id=parent.commit_id,
            episode_index=episode_index,
            message=message,
            config=new_config,
            active_skills=sorted(active_skills),
            meta_code=merged_meta,
            modified_components=modified_comps,
            code_diff=diff_text,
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
        domain: str = "*",
        episode_success: bool | None = None,
        enable_rollback: bool = True,
    ) -> tuple[bool, EvolutionCommit | None, str]:
        """Record objective episode metrics on HEAD and automatically revert if Canary fails.

        Uses domain-aware baseline comparison so transitioning from a high-ceiling task
        domain (+1.25) to a lower-ceiling game domain (+1.03) never causes false rollbacks.
        """
        head = self.head
        prior_domain_hist = list(self._domain_rewards.get(domain, []))
        head.window_rewards.append(round(reward, 4))
        head.window_errors.append(int(malformed_outputs))

        if not enable_rollback or head.parent_id is None:
            if episode_success is not False:
                self._domain_rewards.setdefault(domain, []).append(round(reward, 4))
            self.save()
            return False, None, ""

        parent = self._commits.get(head.parent_id)
        if parent is None:
            self.save()
            return False, None, ""

        rollback_reason = ""
        parent_err_baseline = parent.mean_errors if parent.window_errors else 0.0

        # Trigger 1: Hard structural/execution fault spike
        if malformed_outputs >= 2 and malformed_outputs > parent_err_baseline + 1.0:
            rollback_reason = (
                f"Canary structural fault: errors={malformed_outputs} "
                f"(parent_baseline={parent_err_baseline:.2f})"
            )
        # Trigger 2: Domain-aware objective reward regression
        elif len(head.window_rewards) >= self.canary_window and len(parent.window_rewards) >= 1:
            if prior_domain_hist:
                domain_baseline = sum(prior_domain_hist) / len(prior_domain_hist)
                if reward < domain_baseline - self.degradation_margin and not episode_success:
                    rollback_reason = (
                        f"Canary domain regression ({domain}): reward={reward:.3f} < "
                        f"domain_baseline={domain_baseline:.3f} - margin({self.degradation_margin:.2f})"
                    )
                elif head.mean_reward < domain_baseline - self.degradation_margin and episode_success is None:
                    rollback_reason = (
                        f"Canary reward regression: head_mean={head.mean_reward:.3f} < "
                        f"parent_mean={domain_baseline:.3f} - margin({self.degradation_margin:.2f})"
                    )
            elif episode_success is False and reward < 0.0 and parent.mean_reward > 0.2:
                rollback_reason = (
                    f"Canary cross-domain failure: reward={reward:.3f} (success=False) "
                    f"vs healthy parent_mean={parent.mean_reward:.3f}"
                )
            elif episode_success is None and head.mean_reward < parent.mean_reward - self.degradation_margin:
                rollback_reason = (
                    f"Canary reward regression: head_mean={head.mean_reward:.3f} < "
                    f"parent_mean={parent.mean_reward:.3f} - margin({self.degradation_margin:.2f})"
                )

        if not rollback_reason:
            if episode_success is not False:
                self._domain_rewards.setdefault(domain, []).append(round(reward, 4))
            self.save()
            return False, None, ""

        failed_commit = head
        failed_commit.status = "ROLLED_BACK"
        failed_commit.rollback_reason = rollback_reason
        bad_cfg = HarnessPolicyConfig.from_dict(failed_commit.config_snapshot)
        bad_meta = default_meta_code_snapshot()
        bad_meta.update(failed_commit.meta_code_snapshot or {})
        self._blacklisted_hashes.add(
            self._fingerprint(bad_cfg, failed_commit.active_skills, bad_meta)
        )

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
            comps = ",".join(c.modified_components) if c.modified_components else "init"
            lines.append(
                f"{symbol} {c.commit_id}{head_marker} [{c.status}] ep={c.episode_index} "
                f"mean_reward={c.mean_reward:.3f} n={len(c.window_rewards)} "
                f"skills={len(c.active_skills)} touched=[{comps}]"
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
        meta_code: dict[str, str],
        modified_components: list[str],
        code_diff: str,
    ) -> EvolutionCommit:
        seq = len(self._order)
        fp = self._fingerprint(config, active_skills, meta_code)[:6]
        cid = f"c{seq:03d}_{fp}"
        return EvolutionCommit(
            commit_id=cid,
            parent_id=parent_id,
            episode_index=episode_index,
            message=message,
            config_snapshot=config.to_dict(),
            active_skills=list(active_skills),
            meta_code_snapshot=dict(meta_code),
            modified_components=list(modified_components),
            code_diff=code_diff,
            status="ACTIVE",
        )

    @staticmethod
    def _fingerprint(
        config: HarnessPolicyConfig,
        active_skills: list[str],
        meta_code: dict[str, str],
    ) -> str:
        raw = json.dumps(
            {"cfg": config.to_dict(), "skills": sorted(active_skills), "meta": meta_code},
            sort_keys=True,
        )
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
