"""Built-in Read-Only RSI Observatory (`evogit ui` / `app.py`) supporting BOTH offline simulation and LIVE ModelScope/OpenAI models."""

from __future__ import annotations

import json
import os
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..evolution.harness import EvoGitHarness
from ..llm.client import LLMBackend, OpenAICompatibleClient


def _build_curriculum(episode_limit: int = 12) -> list[Any]:
    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from benchmarks.environments import (
        AGXTacticalArenaEnv,
        OpsPipelineRepairEnv,
        UnseenBlindRuleGameEnv,
        build_season_curriculum,
    )

    if episode_limit == 6:
        # Compact 6-episode cross-domain live API suite (2 Ops -> 2 AGX Arena -> 2 Unseen Blind Game)
        return [
            OpsPipelineRepairEnv(1),
            OpsPipelineRepairEnv(2),
            AGXTacticalArenaEnv(1),
            AGXTacticalArenaEnv(2),
            UnseenBlindRuleGameEnv(1),
            UnseenBlindRuleGameEnv(2),
        ]
    full = build_season_curriculum()
    return full[: max(3, min(len(full), episode_limit))]


def build_live_season_payload(
    *,
    provider: str = "simulated",
    scale: str = "large",
    inject_fault: bool = True,
    enable_rollback: bool = True,
    api_base: str | None = None,
    api_key: str | None = None,
    model_name: str | None = None,
    episode_count: int = 12,
) -> dict[str, Any]:
    """Run a cross-domain RSI season against either SimulatedScaleLLM or a REAL Live API LLM."""
    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from benchmarks.simulated_models import SimulatedScaleLLM

    is_live = provider == "openai"
    resolved_key = api_key or os.environ.get("EVOGIT_API_KEY") or os.environ.get("MODELSCOPE_API_TOKEN") or ""
    resolved_base = api_base or os.environ.get("EVOGIT_API_BASE", "https://api-inference.modelscope.cn/v1")
    resolved_model = model_name or os.environ.get("EVOGIT_MODEL", "Qwen/Qwen2.5-7B-Instruct")

    def _make_backend(with_fault: bool) -> LLMBackend:
        if is_live:
            if not resolved_key:
                raise ValueError(
                    "未检测到 API Token：请在页面顶部填入魔搭 Access Token（或设置环境变量 MODELSCOPE_API_TOKEN）。"
                )
            return OpenAICompatibleClient(
                model_name=resolved_model,
                api_base=resolved_base,
                api_key=resolved_key,
                timeout_sec=75.0,
            )
        return SimulatedScaleLLM(
            scale=scale,
            inject_fault_on_reflection=3 if with_fault else None,
        )

    ep_limit = 6 if (is_live and episode_count > 6) else episode_count

    # 1. Run Frozen Baseline
    frozen_harness = EvoGitHarness(backend=_make_backend(False), state_dir=None)
    f_cfg = frozen_harness.version_tree.current_config()
    f_cfg.cold_start_probe_steps = 0
    frozen_harness.version_tree.head.config_snapshot = f_cfg.to_dict()
    frozen_rewards = [
        frozen_harness.run_episode(env, max_steps=5, enable_rsi=False, enable_rollback=False).total_reward
        for env in _build_curriculum(ep_limit)
    ]

    # 2. Run Naive RSI (or skip 2nd live baseline pass if live API to save 33% token quota & latency unless simulated)
    if is_live:
        naive_rewards = list(frozen_rewards)
    else:
        naive_harness = EvoGitHarness(backend=_make_backend(inject_fault), state_dir=None)
        n_cfg = naive_harness.version_tree.current_config()
        n_cfg.context_token_budget = 6000
        n_cfg.reflection_depth = 2
        naive_harness.version_tree.head.config_snapshot = n_cfg.to_dict()
        naive_rewards = [
            naive_harness.run_episode(env, max_steps=6, enable_rsi=True, enable_rollback=False).total_reward
            for env in _build_curriculum(ep_limit)
        ]

    # 3. Run EvoGit-Harness (Full RSI + Canary Auto-Rollback)
    harness = EvoGitHarness(
        backend=_make_backend(inject_fault),
        state_dir=None,
        canary_window=1,
        degradation_margin=0.15,
    )
    episodes_data: list[dict[str, Any]] = []
    for idx, env in enumerate(_build_curriculum(ep_limit)):
        tr = harness.run_episode(
            env,
            max_steps=5 if is_live else 6,
            enable_rsi=True,
            enable_rollback=enable_rollback,
        )
        episodes_data.append(
            {
                "index": idx + 1,
                "episode_id": tr.episode_id,
                "env_id": tr.env_spec.env_id,
                "domain": tr.env_spec.domain,
                "commit_id": tr.commit_id,
                "evogit_reward": tr.total_reward,
                "naive_reward": round(naive_rewards[idx], 3),
                "frozen_reward": round(frozen_rewards[idx], 3),
                "success": tr.success,
                "malformed_outputs": tr.malformed_outputs,
                "summary": tr.summary,
                "steps": [
                    {
                        "step": s.step_index,
                        "is_probe": s.is_probe_step,
                        "mode": s.strategy_mode,
                        "action": s.action,
                        "skill": s.skill_invoked,
                        "reward": s.reward,
                        "thought": s.thought,
                        "observation": s.observation,
                    }
                    for s in tr.steps
                ],
            }
        )

    return {
        "provider": "openai" if is_live else "simulated",
        "model_label": resolved_model if is_live else f"simulated-{scale}",
        "scale": scale,
        "detected_tier": harness.model_tier.value,
        "head_id": harness.version_tree.head_id,
        "episodes": episodes_data,
        "commits": [c.to_dict() for c in harness.version_tree.commits],
        "memories": [m.to_dict() for m in harness.memory.items],
        "skills": [
            {
                **sk.to_dict(),
                "reliability": round(sk.reliability, 3),
            }
            for sk in harness.skills._skills.values()
        ],
    }


def _load_dashboard_html() -> str:
    html_path = Path(__file__).with_name("dashboard.html")
    return html_path.read_text(encoding="utf-8")


def run_studio_server(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    """Launch the local EvoGit RSI Observatory HTTP server."""
    cached_initial = build_live_season_payload(scale="large", inject_fault=True, enable_rollback=True)

    class StudioHandler(BaseHTTPRequestHandler):
        def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                body = _load_dashboard_html().encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/state":
                self._send_json(cached_initial)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/api/run":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                params = json.loads(raw.decode("utf-8") or "{}")
                try:
                    payload = build_live_season_payload(
                        provider=str(params.get("provider", "simulated")),
                        scale=str(params.get("scale", "large")),
                        inject_fault=bool(params.get("inject_fault", True)),
                        enable_rollback=bool(params.get("enable_rollback", True)),
                        api_base=params.get("api_base"),
                        api_key=params.get("api_key"),
                        model_name=params.get("model_name"),
                        episode_count=int(params.get("episode_count", 12)),
                    )
                    self._send_json(payload)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), StudioHandler)
    url = f"http://{host}:{port}"
    print(f"[EvoGit Observatory] Interactive dashboard listening at {url} (Ctrl+C to stop)")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[EvoGit Observatory] Stopped.")
    finally:
        server.server_close()
