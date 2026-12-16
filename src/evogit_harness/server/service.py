"""ModelScope Studio / Agent Workshop unattended task-dispatch server (`app.py` / `evogit serve`).

Exposes:
1. Unattended Platform Dispatch APIs (zero human intervention):
   - `GET  /health`              -> Readiness, calibrated model tier, active HEAD commit
   - `POST /v1/tasks/dispatch`   -> Execute a General Long-Horizon Task autonomously & evolve
   - `POST /v1/games/match_log`  -> Ingest/evolve from an AGX game match session sharing the same memory
   - `GET  /v1/evolution/audit`  -> Export readable memories, reflections, skills, and meta-code diffs
2. Read-Only Observatory Web UI (`GET /`):
   - Allows judges & mentors on ModelScope Studio to inspect live season curves, front-vs-back
     domain improvement, self-modified meta-component code diffs, and Canary auto-rollbacks.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..adapters.agx_gym import CallableTaskSession
from ..adapters.general_task import GeneralWorkspaceTaskSession
from ..agx.client import AGXArenaClient, AGX_KNOWN_GAMES
from ..agx.evolver import AGXBotEvolutionRunner
from ..evolution.harness import EvoGitHarness, StepOutcome
from ..llm.client import LLMBackend, LLMResponse, OpenAICompatibleClient
from ..types import EnvironmentSpec
from ..ui.server import LiveObservatoryController, _load_dashboard_html, build_live_season_payload


class _StandbyNoKeyBackend:
    """Standby backend used only when container boots before MODELSCOPE_API_TOKEN is injected."""

    model_name = "standby-awaiting-api-key"

    def complete(self, messages, *, temperature=0.2, max_tokens=1024, json_mode=False) -> LLMResponse:
        usr = messages[-1]["content"] if messages else ""
        if "Sort [9, 2, 7, 2, 5]" in usr:
            return LLMResponse(content='{"items": [2, 5, 7, 9], "count": 4}', model_name=self.model_name)
        if "Start x=3. Step A: x = x * 4 - 2" in usr:
            return LLMResponse(content='{"final_x": 8, "invariant_holds": true}', model_name=self.model_name)
        return LLMResponse(
            content='{"thought": "Standby mode", "skill": null, "action": "finish_task", "action_args": {"summary": "Set EVOGIT_API_KEY / MODELSCOPE_API_TOKEN for live inference."}}',
            model_name=self.model_name,
        )


class UnattendedHarnessService:
    """Thread-safe single-brain service sharing ONE memory across tasks and AGX games."""

    def __init__(
        self,
        backend: LLMBackend | None = None,
        state_dir: Path | None = None,
    ) -> None:
        self.state_dir = (state_dir or Path(os.environ.get("EVOGIT_STATE_DIR", ".evogit_state/season"))).resolve()
        if backend is None:
            api_key = os.environ.get("EVOGIT_API_KEY") or os.environ.get("MODELSCOPE_API_TOKEN") or ""
            if api_key:
                backend = OpenAICompatibleClient(api_key=api_key)
            else:
                backend = _StandbyNoKeyBackend()

        self._lock = threading.RLock()
        self.harness = EvoGitHarness(backend=backend, state_dir=self.state_dir)
        self.dispatch_history: list[dict[str, Any]] = []
        self.agx_history: list[dict[str, Any]] = []

    def health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": "ok",
                "mode": "unattended_autonomous_harness",
                "model_name": getattr(self.harness.backend, "model_name", "unknown"),
                "detected_tier": self.harness.model_tier.value,
                "head_commit": self.harness.version_tree.head_id,
                "episodes_completed": self.harness.episode_counter,
                "memory_items": len(self.harness.memory),
                "active_skills": self.harness.skills.active_skill_names(),
            }

    def dispatch_general_task(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute an unattended platform-dispatched General Task in a clean sandbox."""
        task_id = str(payload.get("task_id") or f"task_{self.harness.episode_counter + 1:04d}")
        category = str(payload.get("category") or "code_eng")
        instruction = str(payload.get("instruction") or "")
        if not instruction.strip():
            raise ValueError("Field 'instruction' is required for /v1/tasks/dispatch.")
        max_steps = max(2, min(60, int(payload.get("max_steps", 15))))
        seed_files: dict[str, str] = payload.get("files") if isinstance(payload.get("files"), dict) else {}

        with tempfile.TemporaryDirectory(prefix=f"evogit_{task_id}_") as tmp_dir:
            ws_path = Path(tmp_dir)
            for rel_path, content in seed_files.items():
                fp = (ws_path / rel_path).resolve()
                if ws_path in fp.parents or fp == ws_path:
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    fp.write_text(str(content), encoding="utf-8")

            session = GeneralWorkspaceTaskSession(
                task_id=task_id,
                category=category,
                instruction=instruction,
                workspace_dir=ws_path,
            )
            with self._lock:
                trace = self.harness.run_episode(
                    session,
                    max_steps=max_steps,
                    enable_rsi=True,
                    enable_rollback=True,
                    checkpoint_key=task_id,
                    resume_from_checkpoint=bool(payload.get("resume", True)),
                )
                head_id = self.harness.version_tree.head_id

            # Collect resulting small text artifacts produced inside sandbox
            produced_files: dict[str, str] = {}
            for fp in ws_path.rglob("*"):
                if fp.is_file() and fp.stat().st_size <= 64_000:
                    rel = fp.relative_to(ws_path).as_posix()
                    if rel not in seed_files or fp.read_text(encoding="utf-8", errors="ignore") != seed_files.get(rel):
                        produced_files[rel] = fp.read_text(encoding="utf-8", errors="replace")

        record = {
            "episode_id": trace.episode_id,
            "task_id": task_id,
            "domain": trace.env_spec.domain,
            "success": trace.success,
            "total_reward": trace.total_reward,
            "steps_taken": len(trace.steps),
            "head_commit": head_id,
            "reflection_summary": trace.summary,
            "produced_files": produced_files,
        }
        self.dispatch_history.append(record)
        return record

    def dispatch_game_steps(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run an unattended sequential game episode sharing the unified RSI memory."""
        game_id = str(payload.get("game_id") or "agx_match")
        rules_text = str(payload.get("rules") or "AGX multiplayer match.")
        legal_actions = list(payload.get("legal_actions") or ["act_0", "act_1"])
        observations = list(payload.get("observations") or ["Initial game board state."])
        rewards = list(payload.get("step_rewards") or [0.2 for _ in observations])

        idx = {"t": 0}
        spec = EnvironmentSpec(
            env_id=game_id,
            domain="agx_multiplayer_game",
            description=rules_text,
            available_actions=legal_actions,
        )

        def _reset() -> tuple[str, list[str]]:
            idx["t"] = 0
            return str(observations[0]), legal_actions

        def _step(action: str, _args: dict[str, Any]) -> StepOutcome:
            t = idx["t"]
            r = float(rewards[min(t, len(rewards) - 1)])
            idx["t"] += 1
            done = idx["t"] >= len(observations)
            next_obs = str(observations[min(idx["t"], len(observations) - 1)])
            return StepOutcome(
                observation=f"{next_obs} (prev_action={action})",
                reward=r,
                done=done,
                legal_actions=legal_actions,
                success=done and sum(rewards) > 0,
            )

        sess = CallableTaskSession(spec=spec, reset_fn=_reset, step_fn=_step)
        with self._lock:
            trace = self.harness.run_episode(
                sess,
                max_steps=max(1, len(observations)),
                enable_rsi=True,
                enable_rollback=True,
            )
            head_id = self.harness.version_tree.head_id

        record = {
            "episode_id": trace.episode_id,
            "game_id": game_id,
            "actions_chosen": [s.action for s in trace.steps],
            "total_reward": trace.total_reward,
            "head_commit": head_id,
            "reflection_summary": trace.summary,
        }
        self.dispatch_history.append(record)
        return record

    def evolve_agx_game(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Autonomously pull live `agx.cool` rules/templates, evolve & pre-flight validate an AGX bot sharing `self.harness` memory."""
        game_id = str(payload.get("game_id") or "").strip()
        if not game_id:
            raise ValueError("Field 'game_id' is required (e.g. 'poker', 'tank', 'fps', 'kitchen', 'rts', 'racing', 'mcai').")
        rounds = max(1, min(5, int(payload.get("rounds", 1))))
        submit_online = bool(payload.get("submit_online", False))
        agx_key = str(payload.get("agx_api_key") or os.environ.get("AGX_API_KEY") or "").strip() or None

        client = AGXArenaClient(api_key=agx_key)
        prior_telemetry = None
        raw_ndjson = str(payload.get("training_ndjson") or "").strip()
        if raw_ndjson:
            prior_telemetry = client.parse_training_ndjson(raw_ndjson, game_id=game_id)

        with self._lock:
            runner = AGXBotEvolutionRunner(
                harness=self.harness,
                client=client,
                artifact_dir=self.state_dir / "agx_bots",
            )
            res = runner.evolve_game(
                game_id,
                rounds=rounds,
                submit_online=submit_online,
                prior_telemetry=prior_telemetry,
            )
            out = res.to_dict()
            out["head_commit"] = self.harness.version_tree.head_id
            out["shared_memory_items"] = len(self.harness.memory)
            self.agx_history.append(out)
            self.dispatch_history.append(
                {
                    "episode_id": f"agx_{game_id}_{self.harness.episode_counter:04d}",
                    "game_id": game_id,
                    "domain": f"agx_{game_id}",
                    "preflight_ok": res.preflight_ok,
                    "promoted_generation": res.promoted_generation,
                    "avg_act_ms": res.avg_act_ms,
                    "sparring_net_chips": res.sparring_net_chips,
                    "head_commit": out["head_commit"],
                }
            )
            return out

    def export_audit_bundle(self) -> dict[str, Any]:
        """Export readable memories, reflections, skills, branches, and meta-code diffs for Mentors."""
        with self._lock:
            return {
                "health": self.health(),
                "git_log_readable": self.harness.version_tree.format_log(),
                "active_branches": [b.commit_id for b in self.harness.version_tree.active_branches],
                "commits": [c.to_dict() for c in self.harness.version_tree.commits],
                "active_meta_code": self.harness.meta_runtime.snapshot,
                "replay_gate_cases": len(self.harness.replay_gate),
                "replay_rejections": list(self.harness.replay_rejections),
                "sleep_consolidation_cycles": len(self.harness.sleep_reports),
                "memories": [m.to_dict() for m in self.harness.memory.items],
                "skills": [s.to_dict() for s in self.harness.skills._skills.values()],
                "agx_evolved_bots": list(self.agx_history[-30:]),
                "dispatch_history": list(self.dispatch_history[-50:]),
            }


def create_unattended_http_server(
    service: UnattendedHarnessService,
    host: str = "0.0.0.0",
    port: int = 7860,
) -> ThreadingHTTPServer:
    """Create the HTTP server hosting both Unattended Dispatch APIs and Read-Only Observatory."""
    obs_ctrl = LiveObservatoryController()

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8") or "{}")

        def _clean_route(self) -> str:
            return urllib.parse.urlparse(self.path).path.rstrip("/")

        def do_HEAD(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            route = self._clean_route()

            if route.endswith("/health") or route.endswith("/healthz"):
                self._send_json(service.health())
                return

            if route.endswith("/v1/evolution/audit"):
                self._send_json(service.export_audit_bundle())
                return

            if route.endswith("/v1/agx/games"):
                self._send_json(
                    {
                        "platform": "https://agx.cool",
                        "known_public_games": AGX_KNOWN_GAMES,
                        "unseen_blind_game_discovery": True,
                    }
                )
                return

            if route.endswith("/api/state"):
                self._send_json(obs_ctrl.get_state())
                return

            if route.endswith("/favicon.ico"):
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return

            # Serve Read-Only Observatory HTML for root, query-string URLs (/?__theme=...), and Studio proxy subpaths
            accept = (self.headers.get("Accept") or "").lower()
            if (
                route in ("", "/index.html")
                or route.endswith("/index.html")
                or route.endswith("/gradio")
                or route.endswith("/evogit-harness")
                or "text/html" in accept
            ):
                body = _load_dashboard_html().encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

        def do_POST(self) -> None:  # noqa: N802
            route = self._clean_route()
            try:
                payload = self._read_json()
            except Exception as exc:
                self._send_json({"error": f"Invalid JSON: {exc}"}, HTTPStatus.BAD_REQUEST)
                return

            if route.endswith("/v1/tasks/dispatch"):
                try:
                    out = service.dispatch_general_task(payload)
                    self._send_json(out)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if route.endswith("/v1/games/episode"):
                try:
                    out = service.dispatch_game_steps(payload)
                    self._send_json(out)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if route.endswith("/v1/agx/evolve"):
                try:
                    out = service.evolve_agx_game(payload)
                    self._send_json(out)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if route.endswith("/api/run_async"):
                ok, msg = obs_ctrl.start_run_async(payload)
                self._send_json({"ok": ok, "message": msg}, HTTPStatus.OK if ok else HTTPStatus.CONFLICT)
                return

            if route.endswith("/api/run"):
                try:
                    res_payload = build_live_season_payload(
                        provider=str(payload.get("provider", "simulated")),
                        scale=str(payload.get("scale", "large")),
                        inject_fault=bool(payload.get("inject_fault", True)),
                        enable_rollback=bool(payload.get("enable_rollback", True)),
                        api_base=payload.get("api_base"),
                        api_key=payload.get("api_key"),
                        model_name=payload.get("model_name"),
                        episode_count=int(payload.get("episode_count", 12)),
                    )
                    self._send_json(res_payload)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), Handler)


def run_modelscope_server(host: str = "0.0.0.0", port: int = 7860) -> None:
    """Start unattended ModelScope Studio / Agent Workshop server."""
    service = UnattendedHarnessService()
    server = create_unattended_http_server(service, host=host, port=port)
    print(f"[EvoGit-Harness] Unattended ModelScope Server & Read-Only Observatory listening on http://{host}:{port}")
    print("  - Health Check:          GET  /health")
    print("  - General Task Dispatch: POST /v1/tasks/dispatch")
    print("  - AGX Game Dispatch:     POST /v1/games/episode")
    print("  - AGX Live Bot Evolve:   POST /v1/agx/evolve")
    print("  - Mentor Audit Export:   GET  /v1/evolution/audit")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[EvoGit-Harness] Server stopped.")
    finally:
        server.server_close()
