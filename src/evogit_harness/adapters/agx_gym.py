"""Unified adapters for HKUDS/Game-Anything (agx.cool) Gym environments and ModelScope tasks."""

from __future__ import annotations

import json
from typing import Any, Callable

from ..evolution.harness import StepOutcome
from ..types import EnvironmentSpec


class AGXGymSession:
    """Wraps any Gymnasium / HKUDS `ga_env.GymEnv` environment with `action_mask` support.

    Compatible out-of-the-box with `ga_env.GymEnv` from `HKUDS/Game-Anything`:
    - Reads dynamic legal actions from `info['action_mask']` when present.
    - Maps discrete action labels (`act_0`, `act_1`, ... or custom names) back to env indices.
    """

    def __init__(
        self,
        gym_env: Any,
        spec: EnvironmentSpec,
        action_names: list[str] | None = None,
        seed: int | None = None,
        reset_options: dict[str, Any] | None = None,
    ) -> None:
        self.gym_env = gym_env
        self.spec = spec
        self.seed = seed
        self.reset_options = reset_options
        self.action_names = action_names or list(spec.available_actions)
        self._name_to_idx = {name: i for i, name in enumerate(self.action_names)}

    def reset(self) -> tuple[str, list[str]]:
        kwargs: dict[str, Any] = {}
        if self.seed is not None:
            kwargs["seed"] = self.seed
        if self.reset_options is not None:
            kwargs["options"] = self.reset_options
        obs, info = self.gym_env.reset(**kwargs)
        legal = self._extract_legal_actions(info)
        return self._format_obs(obs, info), legal

    def step(self, action: str, action_args: dict[str, Any]) -> StepOutcome:
        raw_action: Any = self._name_to_idx.get(action, action)
        if isinstance(raw_action, str) and raw_action.startswith("act_"):
            try:
                raw_action = int(raw_action.split("_", 1)[1])
            except ValueError:
                pass

        obs, reward, terminated, truncated, info = self.gym_env.step(raw_action)
        done = bool(terminated or truncated)
        legal = self._extract_legal_actions(info)
        success = bool(info.get("success", done and float(reward) > 0))
        return StepOutcome(
            observation=self._format_obs(obs, info),
            reward=float(reward),
            done=done,
            legal_actions=legal,
            success=success,
            info=dict(info) if isinstance(info, dict) else {},
        )

    def _extract_legal_actions(self, info: Any) -> list[str]:
        if isinstance(info, dict) and "action_mask" in info:
            mask = info["action_mask"]
            names = self.action_names or [f"act_{i}" for i in range(len(mask))]
            legal = [names[i] for i, flag in enumerate(mask) if bool(flag)]
            if legal:
                return legal
        if self.action_names:
            return list(self.action_names)
        n = getattr(getattr(self.gym_env, "action_space", None), "n", 0)
        return [f"act_{i}" for i in range(int(n))]

    @staticmethod
    def _format_obs(obs: Any, info: Any) -> str:
        if isinstance(obs, str):
            text = obs
        else:
            try:
                text = json.dumps(obs, ensure_ascii=False, default=str)
            except Exception:
                text = str(obs)
        if isinstance(info, dict):
            extra = {k: v for k, v in info.items() if k != "action_mask"}
            if extra:
                text = f"{text}\nInfo: {json.dumps(extra, ensure_ascii=False, default=str)}"
        return text


class CallableTaskSession:
    """Lightweight adapter wrapping ModelScope / custom task dispatch callbacks."""

    def __init__(
        self,
        spec: EnvironmentSpec,
        reset_fn: Callable[[], tuple[str, list[str]]],
        step_fn: Callable[[str, dict[str, Any]], StepOutcome],
    ) -> None:
        self.spec = spec
        self._reset_fn = reset_fn
        self._step_fn = step_fn

    def reset(self) -> tuple[str, list[str]]:
        return self._reset_fn()

    def step(self, action: str, action_args: dict[str, Any]) -> StepOutcome:
        return self._step_fn(action, action_args)
