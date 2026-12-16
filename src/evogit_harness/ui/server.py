"""Built-in Web Studio server (`evogit ui`) for interactive Long-Horizon RSI inspection.

Provides:
- Interactive Evolution Git Tree (`commit / diff / Canary rollback` explorer)
- Episode-by-episode cross-domain trajectory & reward curve visualizer
- 5-stratum Hierarchical Memory Explorer with live utility bars
- Self-Growing Python Skill Sandbox code & reliability inspector
"""

from __future__ import annotations

import json
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..evolution.harness import EvoGitHarness


def build_live_season_payload(
    *,
    scale: str = "large",
    inject_fault: bool = True,
    enable_rollback: bool = True,
) -> dict[str, Any]:
    """Run a 12-episode cross-domain season and return full visual telemetry."""
    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from benchmarks.environments import build_season_curriculum
    from benchmarks.simulated_models import SimulatedScaleLLM

    # 1. Run Frozen Baseline for side-by-side curve comparison
    frozen_harness = EvoGitHarness(
        backend=SimulatedScaleLLM(scale=scale, inject_fault_on_reflection=None),
        state_dir=None,
    )
    f_cfg = frozen_harness.version_tree.current_config()
    f_cfg.cold_start_probe_steps = 0
    frozen_harness.version_tree.head.config_snapshot = f_cfg.to_dict()
    frozen_rewards = [
        frozen_harness.run_episode(env, max_steps=6, enable_rsi=False, enable_rollback=False).total_reward
        for env in build_season_curriculum()
    ]

    # 2. Run Naive Unchecked RSI for side-by-side curve comparison
    naive_harness = EvoGitHarness(
        backend=SimulatedScaleLLM(
            scale=scale,
            inject_fault_on_reflection=3 if inject_fault else None,
        ),
        state_dir=None,
    )
    n_cfg = naive_harness.version_tree.current_config()
    n_cfg.context_token_budget = 6000
    n_cfg.reflection_depth = 2
    naive_harness.version_tree.head.config_snapshot = n_cfg.to_dict()
    naive_rewards = [
        naive_harness.run_episode(env, max_steps=6, enable_rsi=True, enable_rollback=False).total_reward
        for env in build_season_curriculum()
    ]

    # 3. Run EvoGit-Harness
    harness = EvoGitHarness(
        backend=SimulatedScaleLLM(
            scale=scale,
            inject_fault_on_reflection=3 if inject_fault else None,
        ),
        state_dir=None,
        canary_window=1,
        degradation_margin=0.15,
    )
    episodes_data: list[dict[str, Any]] = []
    for idx, env in enumerate(build_season_curriculum()):
        tr = harness.run_episode(
            env,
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
                "naive_reward": round(naive_rewards[idx], 3),
                "frozen_reward": round(frozen_rewards[idx], 3),
                "success": tr.success,
                "malformed_outputs": tr.malformed_outputs,
                "summary": tr.summary,
                "steps": [
                    {
                        "step": s.step_index,
                        "is_probe": s.is_probe_step,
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
    """Launch the local EvoGit Web Studio HTTP server."""
    cached_initial = build_live_season_payload(scale="large", inject_fault=True, enable_rollback=True)

    class StudioHandler(BaseHTTPRequestHandler):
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
                body = json.dumps(cached_initial, ensure_ascii=False).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/api/run":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                params = json.loads(raw.decode("utf-8") or "{}")
                payload = build_live_season_payload(
                    scale=str(params.get("scale", "large")),
                    inject_fault=bool(params.get("inject_fault", True)),
                    enable_rollback=bool(params.get("enable_rollback", True)),
                )
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), StudioHandler)
    url = f"http://{host}:{port}"
    print(f"[EvoGit Studio] Interactive dashboard listening at {url} (Ctrl+C to stop)")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[EvoGit Studio] Stopped.")
    finally:
        server.server_close()
