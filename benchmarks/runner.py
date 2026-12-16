"""Reproducible multi-scale ablation runner for EvoGit-Harness.

Compares three configurations across Small / Medium / Large model profiles on a
12-episode continuous season (General Ops -> AGX Tactical Game -> Unseen Blind Game),
including a mid-season toxic self-modification fault injection at reflection #3:
1. Frozen Baseline (enable_rsi=False)
2. Naive RSI without Canary Rollback (enable_rsi=True, enable_rollback=False)
3. EvoGit-Harness Full (enable_rsi=True, enable_rollback=True)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evogit_harness.evolution.harness import EvoGitHarness
from evogit_harness.llm.client import LLMBackend, OpenAICompatibleClient

from .environments import (
    AGXTacticalArenaEnv,
    OpsPipelineRepairEnv,
    UnseenBlindRuleGameEnv,
    build_season_curriculum,
)
from .simulated_models import SimulatedScaleLLM


@dataclass
class MethodSummary:
    method: str
    scale: str
    detected_tier: str
    early_reward: float
    late_reward: float
    mean_reward: float
    success_rate: float
    blind_game_success_rate: float
    skills_learned: int
    rollbacks_triggered: int
    replay_blocks: int = 0
    sleep_cycles: int = 0
    active_branches: int = 1
    git_log: str = ""


def _run_single_condition(
    *,
    method_name: str,
    scale_label: str,
    backend: LLMBackend,
    enable_rsi: bool,
    enable_rollback: bool,
    enable_scale_guard: bool = True,
    compact_live: bool = False,
) -> MethodSummary:
    harness = EvoGitHarness(
        backend=backend,
        state_dir=None,
        canary_window=1,
        degradation_margin=0.15,
        max_active_branches=3 if enable_rollback else 1,
        enable_replay_gate=enable_rollback,
    )
    ok_clean, msg = harness.audit_clean_initial_state()
    if not ok_clean:
        raise RuntimeError(f"Fairness audit failed: {msg}")

    # Configure ablation flags cleanly on root commit snapshot
    cfg = harness.version_tree.current_config()
    if not enable_rsi:
        cfg.cold_start_probe_steps = 0
    if not enable_scale_guard:
        # Unchecked naive RSI: fixed oversized budget & unrestricted prompt self-editing on all models
        cfg.context_token_budget = 6000
        cfg.reflection_depth = 2
    harness.version_tree.head.config_snapshot = cfg.to_dict()

    if compact_live:
        curriculum = [
            OpsPipelineRepairEnv(1),
            OpsPipelineRepairEnv(2),
            AGXTacticalArenaEnv(1),
            AGXTacticalArenaEnv(2),
            UnseenBlindRuleGameEnv(1),
            UnseenBlindRuleGameEnv(2),
        ]
    else:
        curriculum = build_season_curriculum()
    traces = []
    for env in curriculum:
        tr = harness.run_episode(
            env,
            max_steps=6,
            enable_rsi=enable_rsi,
            enable_rollback=enable_rollback,
        )
        traces.append(tr)

    rewards = [t.total_reward for t in traces]
    half = max(1, len(rewards) // 3)
    early = sum(rewards[:half]) / half
    late = sum(rewards[-half:]) / half
    mean_r = sum(rewards) / len(rewards)
    succ = sum(1 for t in traces if t.success) / len(traces)
    blind_traces = [t for t in traces if t.env_spec.domain == "unseen_blind_game"]
    blind_succ = sum(1 for t in blind_traces if t.success) / max(1, len(blind_traces))
    rollbacks = sum(1 for c in harness.version_tree.commits if c.status == "ROLLED_BACK")

    return MethodSummary(
        method=method_name,
        scale=scale_label,
        detected_tier=harness.model_tier.value,
        early_reward=round(early, 3),
        late_reward=round(late, 3),
        mean_reward=round(mean_r, 3),
        success_rate=round(succ, 3),
        blind_game_success_rate=round(blind_succ, 3),
        skills_learned=len(harness.skills.active_skills()),
        rollbacks_triggered=rollbacks,
        replay_blocks=len(harness.replay_rejections),
        sleep_cycles=len(harness.sleep_reports),
        active_branches=len(harness.version_tree.active_branches),
        git_log=harness.version_tree.format_log(),
    )


def run_ablation_suite(
    provider: str = "simulated",
    model_name: str | None = None,
    output_json: Path | None = None,
) -> list[MethodSummary]:
    results: list[MethodSummary] = []

    if provider == "openai":
        live_name = model_name or "Qwen/Qwen4-35B-A3B"
        for label, rsi, rb in [
            ("Frozen Baseline (Live)", False, False),
            ("EvoGit-Harness (Full RSI Live)", True, True),
        ]:
            client = OpenAICompatibleClient(model_name=live_name)
            results.append(
                _run_single_condition(
                    method_name=label,
                    scale_label=live_name,
                    backend=client,
                    enable_rsi=rsi,
                    enable_rollback=rb,
                    compact_live=True,
                )
            )
    else:
        for scale in ("small", "medium", "large"):
            # 1. Frozen Baseline
            results.append(
                _run_single_condition(
                    method_name="Frozen Baseline",
                    scale_label=scale,
                    backend=SimulatedScaleLLM(scale=scale, inject_fault_on_reflection=None),
                    enable_rsi=False,
                    enable_rollback=False,
                )
            )
            # 2. Naive RSI (Unchecked: no scale guard, no Canary Rollback) facing bad self-edit at reflection #3
            results.append(
                _run_single_condition(
                    method_name="Naive RSI (Unchecked)",
                    scale_label=scale,
                    backend=SimulatedScaleLLM(scale=scale, inject_fault_on_reflection=3),
                    enable_rsi=True,
                    enable_rollback=False,
                    enable_scale_guard=False,
                )
            )
            # 3. EvoGit-Harness (Full RSI + Canary Auto-Rollback) facing the exact same fault
            results.append(
                _run_single_condition(
                    method_name="EvoGit-Harness (Full)",
                    scale_label=scale,
                    backend=SimulatedScaleLLM(scale=scale, inject_fault_on_reflection=3),
                    enable_rsi=True,
                    enable_rollback=True,
                )
            )

    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        payload: list[dict[str, Any]] = [r.__dict__ for r in results]
        output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return results


def format_markdown_table(results: list[MethodSummary]) -> str:
    lines = [
        "| Model Scale | Detected Tier | Method | Mean Reward | Win/Success Rate | Unseen Blind-Game Win | Active Skills | Replay Blocks / Rollbacks |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r.scale}` | `{r.detected_tier}` | **{r.method}** | "
            f"`{r.mean_reward:+.3f}` | `{r.success_rate:.1%}` | `{r.blind_game_success_rate:.1%}` | "
            f"`{r.skills_learned}` | `{r.replay_blocks} / {r.rollbacks_triggered}` |"
        )
    return "\n".join(lines)
