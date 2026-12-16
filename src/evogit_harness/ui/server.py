"""Built-in Read-Only RSI Observatory (`evogit ui` / `app.py`) with Live Streaming Real-Model Curves.

Features:
- Loads persisted 100% REAL `Qwen/Qwen4-35B-A3B` trajectory curves by default when present.
- Supports progressive episode-by-episode background streaming (`on_progress` callback) so
  live LLM runs draw real data points onto the browser curve dynamically as each episode finishes.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from ..evolution.harness import EvoGitHarness
from ..llm.client import LLMBackend, OpenAICompatibleClient


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_persisted_real_curve_path() -> Path:
    return _repo_root() / "benchmarks" / "results" / "live_qwen4_season_curve.json"


def load_initial_observatory_state() -> dict[str, Any]:
    """Prefer 100% REAL persisted ModelScope Qwen4 curve on startup; fallback to simulated only if missing."""
    real_path = default_persisted_real_curve_path()
    if real_path.exists():
        try:
            data = json.loads(real_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("episodes"):
                return data
        except Exception:
            pass
    return build_live_season_payload(scale="large", inject_fault=True, enable_rollback=True)


def _build_curriculum(episode_limit: int = 12) -> list[Any]:
    root = _repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from benchmarks.environments import (
        AGXTacticalArenaEnv,
        OpsPipelineRepairEnv,
        UnseenBlindRuleGameEnv,
        build_season_curriculum,
    )

    if episode_limit == 6:
        # 6-episode cross-domain suite: 2 Ops (mod-997) -> 2 AGX Arena -> 2 Unseen Blind Game (mod-89)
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
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run a cross-domain RSI season against either a REAL Live API LLM or SimulatedScaleLLM."""
    root = _repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from benchmarks.simulated_models import SimulatedScaleLLM

    is_live = provider == "openai"
    resolved_key = api_key or os.environ.get("EVOGIT_API_KEY") or os.environ.get("MODELSCOPE_API_TOKEN") or ""
    resolved_base = api_base or os.environ.get("EVOGIT_API_BASE", "https://api-inference.modelscope.cn/v1")
    resolved_model = model_name or os.environ.get("EVOGIT_MODEL", "Qwen/Qwen4-35B-A3B")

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

    # Run Frozen Baseline & EvoGit-Harness interleaved episode-by-episode so live streaming charts draw both curves together!
    frozen_harness = EvoGitHarness(backend=_make_backend(False), state_dir=None)
    f_cfg = frozen_harness.version_tree.current_config()
    f_cfg.cold_start_probe_steps = 0
    frozen_harness.version_tree.head.config_snapshot = f_cfg.to_dict()

    naive_harness: EvoGitHarness | None = None
    if not is_live:
        naive_harness = EvoGitHarness(
            backend=_make_backend(inject_fault),
            state_dir=None,
            max_active_branches=1,
            enable_replay_gate=False,
        )
        n_cfg = naive_harness.version_tree.current_config()
        n_cfg.context_token_budget = 6000
        n_cfg.reflection_depth = 2
        naive_harness.version_tree.head.config_snapshot = n_cfg.to_dict()

    harness = EvoGitHarness(
        backend=_make_backend(inject_fault),
        state_dir=None,
        canary_window=1,
        degradation_margin=0.15,
        # When user explicitly checks fault-injection demo in simulated mode, show online Canary Rollback visually
        enable_replay_gate=(not inject_fault) if not is_live else True,
    )

    frozen_envs = _build_curriculum(ep_limit)
    naive_envs = _build_curriculum(ep_limit)
    evogit_envs = _build_curriculum(ep_limit)
    episodes_data: list[dict[str, Any]] = []

    def _snapshot(running_status: str = "") -> dict[str, Any]:
        return {
            "is_real_model": is_live,
            "provider": "openai" if is_live else "simulated",
            "model_label": resolved_model if is_live else f"simulated-{scale}",
            "scale": scale,
            "detected_tier": harness.model_tier.value,
            "head_id": harness.version_tree.head_id,
            "active_branches": [b.commit_id for b in harness.version_tree.active_branches],
            "replay_rejections": list(harness.replay_rejections),
            "sleep_cycles": len(harness.sleep_reports),
            "running_status": running_status,
            "total_target_episodes": ep_limit,
            "episodes": list(episodes_data),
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

    for idx in range(ep_limit):
        if on_progress:
            on_progress(_snapshot(f"正在调用 {resolved_model if is_live else scale} 推演第 {idx + 1}/{ep_limit} 局..."))

        f_tr = frozen_harness.run_episode(frozen_envs[idx], max_steps=6, enable_rsi=False, enable_rollback=False)
        n_reward: float | None
        if naive_harness is not None:
            n_reward = round(
                naive_harness.run_episode(
                    naive_envs[idx], max_steps=6, enable_rsi=True, enable_rollback=False
                ).total_reward,
                3,
            )
        else:
            n_reward = None

        tr = harness.run_episode(
            evogit_envs[idx],
            max_steps=6,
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
                "naive_reward": n_reward,
                "frozen_reward": round(f_tr.total_reward, 3),
                "success": tr.success,
                "malformed_outputs": tr.malformed_outputs,
                "summary": tr.summary,
                "steps": [
                    {
                        "step": s.step_index,
                        "is_probe": s.is_probe_step,
                        "mode": s.strategy_mode,
                        "action": s.action,
                        "args": s.action_args,
                        "skill": s.skill_invoked,
                        "skill_output": s.skill_output,
                        "reward": s.reward,
                        "thought": s.thought,
                        "observation": s.observation,
                    }
                    for s in tr.steps
                ],
            }
        )
        if on_progress:
            on_progress(_snapshot(f"已完成第 {idx + 1}/{ep_limit} 局 ({tr.env_spec.env_id})"))

    final_payload = _snapshot("")
    if is_live and len(episodes_data) >= 4:
        try:
            save_p = default_persisted_real_curve_path()
            save_p.parent.mkdir(parents=True, exist_ok=True)
            save_p.write_text(json.dumps(final_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    return final_payload


class LiveObservatoryController:
    """Manages initial real-curve state and non-blocking live episode-by-episode runs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, Any] = load_initial_observatory_state()
        self._running = False
        self._error = ""

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            out = dict(self._state)
            out["running"] = self._running
            out["last_error"] = self._error
            return out

    def start_run_async(self, params: dict[str, Any]) -> tuple[bool, str]:
        with self._lock:
            if self._running:
                return False, "已有正在运行的实时推演任务，请等待当前赛季跑完。"
            self._running = True
            self._error = ""

        def _on_prog(partial: dict[str, Any]) -> None:
            with self._lock:
                if partial.get("episodes"):
                    self._state = partial
                else:
                    self._state["running_status"] = partial.get("running_status", "")

        def _worker() -> None:
            try:
                final = build_live_season_payload(
                    provider=str(params.get("provider", "openai")),
                    scale=str(params.get("scale", "large")),
                    inject_fault=bool(params.get("inject_fault", True)),
                    enable_rollback=bool(params.get("enable_rollback", True)),
                    api_base=params.get("api_base"),
                    api_key=params.get("api_key"),
                    model_name=params.get("model_name"),
                    episode_count=int(params.get("episode_count", 6 if params.get("provider") == "openai" else 12)),
                    on_progress=_on_prog,
                )
                with self._lock:
                    self._state = final
            except Exception as exc:
                with self._lock:
                    self._error = str(exc)
            finally:
                with self._lock:
                    self._running = False
                    self._state["running_status"] = ""

        threading.Thread(target=_worker, daemon=True).start()
        return True, "started"


def _load_dashboard_html() -> str:
    html_path = Path(__file__).with_name("dashboard.html")
    return html_path.read_text(encoding="utf-8")


def run_studio_server(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    """Launch the local EvoGit RSI Observatory HTTP server."""
    ctrl = LiveObservatoryController()

    class StudioHandler(BaseHTTPRequestHandler):
        def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0].rstrip("/") in ("", "/index.html"):
                body = _load_dashboard_html().encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path.split("?", 1)[0].endswith("/api/state"):
                self._send_json(ctrl.get_state())
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self) -> None:  # noqa: N802
            route = self.path.split("?", 1)[0].rstrip("/")
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            params = json.loads(raw.decode("utf-8") or "{}")

            if route.endswith("/api/run_async"):
                ok, msg = ctrl.start_run_async(params)
                self._send_json({"ok": ok, "message": msg}, HTTPStatus.OK if ok else HTTPStatus.CONFLICT)
                return

            if route.endswith("/api/run"):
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
