"""Intrinsic Self-Critic for closed-season evaluation without live external reward labels.

In real long-horizon competitions, platforms frequently dispatch blind tasks where
ground-truth scores are withheld until season end. `IntrinsicTrajectoryCritic`
derives a calibrated surrogate reward and success estimate strictly from observable
execution invariants (JSON/mask hygiene, tool/runtime errors, loop stagnation,
probe-verify-commit discipline, and terminal state telemetry).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..types import EpisodeTrace

_ERROR_MARKERS = (
    "critical failure",
    "traceback",
    "backfired",
    "crashed",
    "exception",
    "rollback forced",
    "strike failed",
    "illegal",
)

_DIAGNOSTIC_VERBS = (
    "inspect",
    "probe",
    "scout",
    "check",
    "dry_run",
    "verify",
    "read_file",
    "list_files",
    "grep_search",
    "tune_shield",
)


@dataclass
class IntrinsicEvaluation:
    """Autonomous self-assessment computed when external ground-truth score is hidden."""

    surrogate_reward: float
    inferred_success: bool
    hygiene_score: float
    stagnation_loops: int
    rationale: str


class IntrinsicTrajectoryCritic:
    """Scores episode quality from pure execution observables with zero external labels."""

    def evaluate(self, trace: EpisodeTrace) -> IntrinsicEvaluation:
        if not trace.steps:
            return IntrinsicEvaluation(
                surrogate_reward=-0.60,
                inferred_success=False,
                hygiene_score=0.0,
                stagnation_loops=0,
                rationale="Empty trajectory with 0 executed steps.",
            )

        n_steps = len(trace.steps)
        # 1. Detect consecutive action stagnation loops
        loops = 0
        for idx in range(1, n_steps):
            prev_s, curr_s = trace.steps[idx - 1], trace.steps[idx]
            if prev_s.action == curr_s.action and prev_s.action_args == curr_s.action_args:
                loops += 1

        # 2. Scan observations for explicit runtime crash / backfire signals
        crash_hits = 0
        for s in trace.steps:
            obs_low = s.observation.lower()
            if s.error or any(m in obs_low for m in _ERROR_MARKERS):
                crash_hits += 1

        # 3. Check diagnostic / prerequisite verification discipline
        ran_diagnostics = any(
            s.is_probe_step or any(v in s.action.lower() for v in _DIAGNOSTIC_VERBS)
            for s in trace.steps
        )
        used_verified_skill = any(
            bool(s.skill_invoked) and not str(s.skill_output or "").startswith("SKILL_ERR:")
            for s in trace.steps
        )

        # 4. Composite surrogate reward in [-1.0, +1.25]
        hygiene = max(0.0, 1.0 - 0.30 * trace.malformed_outputs - 0.25 * trace.tool_errors - 0.25 * loops)
        score = 0.35 * hygiene
        if ran_diagnostics:
            score += 0.35
        elif n_steps == 1:
            # Blind step-0 terminal rush without any inspection
            score -= 0.45

        if used_verified_skill:
            score += 0.25

        if crash_hits > 0:
            score -= 0.45 * min(2, crash_hits)
        else:
            score += 0.25

        score = round(max(-1.0, min(1.25, score)), 4)
        inferred_ok = (crash_hits == 0) and (trace.malformed_outputs == 0) and (score >= 0.45)

        rationale = (
            f"IntrinsicCritic(score={score:+.2f}, ok={inferred_ok}): "
            f"diagnostics={ran_diagnostics}, skill_used={used_verified_skill}, "
            f"crashes={crash_hits}, malformed={trace.malformed_outputs}, loops={loops}"
        )
        return IntrinsicEvaluation(
            surrogate_reward=score,
            inferred_success=inferred_ok,
            hygiene_score=round(hygiene, 3),
            stagnation_loops=loops,
            rationale=rationale,
        )
