"""Unattended General Long-Horizon Task adapter for platform-dispatched engineering/research/ops tasks.

Wraps real sandboxed workspace tools (`list_files`, `read_file`, `grep_search`,
`write_file`, `edit_file`, `run_python`, `run_shell`, `finish_task`) as an
`EnvironmentSession` so platform-dispatched General Tasks (70% of Topic 4.3 score)
and AGX Multiplayer Games (30% of Topic 4.3 score) share the exact same unattended
`EvoGitHarness` runtime and persistent memory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..evolution.harness import StepOutcome
from ..planner.checkpoint import LongHorizonCheckpoint
from ..types import EnvironmentSpec
from ..workspace.tools import WorkspacePermissions, WorkspaceToolset


class GeneralWorkspaceTaskSession:
    """Unattended task session driven by platform task spec and objective verification."""

    def __init__(
        self,
        *,
        task_id: str,
        category: str,  # e.g. "code_eng", "info_retrieval", "data_analysis", "tool_ops", "multi_step_plan"
        instruction: str,
        workspace_dir: Path,
        permissions: WorkspacePermissions | None = None,
        verifier_fn: Callable[[Path, str], tuple[float, bool, str]] | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.permissions = permissions or WorkspacePermissions(allow_write=True, allow_shell=True)
        self.toolset = WorkspaceToolset(self.workspace_dir, self.permissions)
        self.instruction = instruction
        self.verifier_fn = verifier_fn

        tool_docs = self.toolset.tool_schemas_prompt(self.permissions)
        self.spec = EnvironmentSpec(
            env_id=task_id,
            domain=f"general_{category}",
            description=f"{instruction}\n\nTool Reference:\n{tool_docs}",
            available_actions=self.toolset.available_tool_names(),
        )
        self._verified_runs = 0
        self._step_errors = 0

    def bind_checkpoint(self, ckpt: LongHorizonCheckpoint) -> None:
        """Bind active episode checkpoint so agent milestone/finding tools persist seamlessly."""
        self.toolset.checkpoint = ckpt

    def reset(self) -> tuple[str, list[str]]:
        self._verified_runs = 0
        self._step_errors = 0
        initial_listing = self.toolset.list_files(".", max_depth=2).output
        obs = (
            f"DISPATCHED TASK [{self.spec.env_id}]:\n{self.instruction}\n\n"
            f"Initial Workspace Files:\n{initial_listing}"
        )
        return obs, self.toolset.available_tool_names()

    def step(self, action: str, action_args: dict[str, Any]) -> StepOutcome:
        legal = self.toolset.available_tool_names()
        res = self.toolset.execute(action, action_args)

        if action == "finish_task":
            summary = str(action_args.get("summary", res.output))
            if self.verifier_fn is not None:
                reward, ok, detail = self.verifier_fn(self.workspace_dir, summary)
                return StepOutcome(
                    observation=f"Objective Verifier: {detail}",
                    reward=float(reward),
                    done=True,
                    legal_actions=[],
                    success=bool(ok),
                )
            # Intrinsic unattended self-verification score when external judge scores offline
            intrinsic_ok = self._step_errors == 0 or self._verified_runs > 0
            intrinsic_reward = 0.85 if (self._verified_runs > 0 and self._step_errors == 0) else (0.50 if intrinsic_ok else -0.20)
            return StepOutcome(
                observation=f"Task submitted cleanly: {summary}",
                reward=intrinsic_reward,
                done=True,
                legal_actions=[],
                success=intrinsic_ok,
            )

        if res.ok and action in ("run_python", "run_shell"):
            self._verified_runs += 1

        if not res.ok:
            self._step_errors += 1
            return StepOutcome(
                observation=f"Tool `{action}` ERROR:\n{res.output}",
                reward=-0.12,
                done=False,
                legal_actions=legal,
                info={"error": f"{action}_failed"},
            )

        return StepOutcome(
            observation=f"Tool `{action}` OK:\n{res.output[:2400]}",
            reward=0.08,
            done=False,
            legal_actions=legal,
        )
