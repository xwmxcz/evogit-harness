"""Official REST v1 client for AGX Arena (`https://agx.cool/api/v1`).

Supports all 7 public AIHT 2027 Topic 4.3 multiplayer games AND dynamic discovery
of unseen blind-season games:
- Public endpoints (zero credentials needed): contest discovery, live `rules_markdown`,
  `example_code`, Python starter `templates/{game_id}`, and leaderboards.
- Authenticated endpoints (`Authorization: Bearer <AGX_API_KEY>`):
  * JavaScript 2-phase idempotent submission (`tank`, `poker`, or unseen JS games)
  * Python ZIP bundle upload, admission polling & version activation (`fps`, `kitchen`,
    `rts`, `racing`, `mcai`, or unseen Python games)
  * `training.jsonl` NDJSON trajectory export & fault/outcome parsing.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from dataclasses import dataclass, field
from typing import Any

# Canonical metadata for the 7 public AGX multiplayer games (unseen blind games are auto-discovered!)
AGX_KNOWN_GAMES: dict[str, dict[str, Any]] = {
    "tank": {
        "title": "多人坦克大战",
        "language": "javascript",
        "max_act_ms": 200.0,
        "default_competition_id": "4e549814-238e-529f-a048-6dc71fadd109",
    },
    "poker": {
        "title": "多人德州扑克",
        "language": "javascript",
        "max_act_ms": 200.0,
        "default_competition_id": "b70f410e-2e0b-5136-8883-2e81f340cb7e",
    },
    "fps": {
        "title": "多人枪战：爆破模式",
        "language": "python",
        "max_act_ms": 50.0,
        "default_competition_id": "2a97f94f-816a-52b7-b4b8-5925db160245",
    },
    "kitchen": {
        "title": "多人合作厨房",
        "language": "python",
        "max_act_ms": 200.0,
        "max_action_bytes": 2736,
        "default_competition_id": "6aa216ea-b537-59c3-bbf5-2f39e6f89ce5",
    },
    "rts": {
        "title": "多人即时战略",
        "language": "python",
        "max_act_ms": 200.0,
        "default_competition_id": "49417eab-c022-53ad-b143-ac4baadcdf5f",
    },
    "racing": {
        "title": "多人赛车 (AGX 方程式)",
        "language": "python",
        "max_act_ms": 200.0,
        "requires_design_json": True,
        "default_competition_id": "1eb91364-950b-5725-aa4b-3501b16860ec",
    },
    "mcai": {
        "title": "起床战争 (BedWars)",
        "language": "python",
        "max_act_ms": 20.0,
        "default_competition_id": "11466c0a-1bc8-5033-b8d1-93b67b4dd02a",
    },
}


@dataclass
class AGXGameProfile:
    """Live game specification fetched dynamically from `agx.cool/api/v1`."""

    game_id: str
    title: str
    language: str  # "javascript" | "python"
    rules_version: str
    participant_count: int
    rules_markdown: str
    example_code: str
    extra_template_files: dict[str, str] = field(default_factory=dict)
    competition_id: str = ""
    limits: dict[str, Any] = field(default_factory=dict)


@dataclass
class MatchTelemetryDigest:
    """Compact summary parsed from an AGX `training.jsonl` NDJSON export."""

    job_id: str
    game_id: str
    seat: int
    total_decisions: int
    fault_count: int
    fault_samples: list[str] = field(default_factory=list)
    rank: int | None = None
    score: float | None = None
    sample_decisions: list[dict[str, Any]] = field(default_factory=list)


class AGXArenaClient:
    """Zero-dependency HTTP client implementing the AGX Arena v1 OpenAPI specification."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_sec: float = 25.0,
    ) -> None:
        self.api_key = (api_key or os.environ.get("AGX_API_KEY") or "").strip()
        self.base_url = (base_url or os.environ.get("AGX_API_BASE") or "https://agx.cool/api/v1").rstrip("/")
        self.timeout_sec = timeout_sec

    # ------------------------------------------------------------------
    # 1. Public Discovery & Dynamic Rule/Template Fetching (No Key Needed)
    # ------------------------------------------------------------------
    def list_open_contests(self, limit: int = 30) -> list[dict[str, Any]]:
        data, _ = self._request("GET", f"/discovery/contests?status=open&limit={limit}&offset=0")
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for key in ("items", "contests", "data", "results"):
                if isinstance(data.get(key), list):
                    return data[key]
        return []

    def fetch_game_profile(self, game_id: str) -> AGXGameProfile:
        """Dynamically fetch live rules, template code, and open competition ID for ANY game_id."""
        known = AGX_KNOWN_GAMES.get(game_id, {})
        game_data, _ = self._request("GET", f"/games/{urllib.parse.quote(game_id)}")
        if not isinstance(game_data, dict):
            game_data = {}

        # Probe Python submission template endpoint to auto-detect Python vs JS even on unseen blind games!
        py_tpl: dict[str, Any] = {}
        try:
            tpl_resp, status = self._request(
                "GET", f"/python-submissions/templates/{urllib.parse.quote(game_id)}", allow_404=True
            )
            if status == 200 and isinstance(tpl_resp, dict):
                py_tpl = tpl_resp
        except Exception:
            py_tpl = {}

        extra_files: dict[str, str] = {}
        example_code = str(game_data.get("example_code") or "")
        language = str(known.get("language") or "")

        if py_tpl:
            language = "python"
            files_obj = py_tpl.get("files") or py_tpl.get("template_files") or {}
            if isinstance(files_obj, dict):
                for fname, fcontent in files_obj.items():
                    content_str = fcontent.get("content", "") if isinstance(fcontent, dict) else str(fcontent)
                    if fname == "agent.py":
                        example_code = content_str or example_code
                    else:
                        extra_files[fname] = content_str
            elif isinstance(files_obj, list):
                for entry in files_obj:
                    if isinstance(entry, dict) and entry.get("path"):
                        p_str = str(entry["path"]).lstrip("/")
                        raw_src = entry.get("source") if "source" in entry else entry.get("content", "")
                        c_str = str(raw_src or "")
                        if p_str == "agent.py":
                            example_code = c_str or example_code
                        else:
                            extra_files[p_str] = c_str
            if not example_code and isinstance(py_tpl.get("agent_code"), str):
                example_code = py_tpl["agent_code"]
        elif not language:
            language = "javascript"

        # Resolve active open competition UUID
        comp_id = str(known.get("default_competition_id") or "")
        try:
            comps, st_c = self._request(
                "GET", f"/competitions?game_id={urllib.parse.quote(game_id)}&status=open", allow_404=True
            )
            comp_list = comps if isinstance(comps, list) else (comps.get("items") or comps.get("competitions") or []) if isinstance(comps, dict) else []
            if st_c == 200 and comp_list and isinstance(comp_list[0], dict):
                comp_id = str(comp_list[0].get("id") or comp_list[0].get("competition_id") or comp_id)
        except Exception:
            pass

        rules_md = str(
            game_data.get("rules_markdown")
            or game_data.get("description")
            or py_tpl.get("rules_markdown")
            or ""
        )
        rules_ver = str(
            game_data.get("rules_version")
            or (py_tpl.get("profile") or {}).get("rules_version")
            or "unknown"
        )
        p_count = int(game_data.get("participant_count") or 4)
        title = str(game_data.get("name") or game_data.get("title") or known.get("title") or game_id)
        limits = dict(game_data.get("limits") or {})

        return AGXGameProfile(
            game_id=game_id,
            title=title,
            language=language,
            rules_version=rules_ver,
            participant_count=p_count,
            rules_markdown=rules_md,
            example_code=example_code,
            extra_template_files=extra_files,
            competition_id=comp_id,
            limits=limits,
        )

    def get_leaderboard(self, competition_id: str) -> list[dict[str, Any]]:
        data, _ = self._request("GET", f"/competitions/{urllib.parse.quote(competition_id)}/leaderboard")
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return list(data.get("entries") or data.get("leaderboard") or data.get("items") or [])
        return []

    # ------------------------------------------------------------------
    # 2. Packaging & Authenticated Submission Pipelines (JS & Python)
    # ------------------------------------------------------------------
    @staticmethod
    def build_python_bundle_zip(agent_py: str, extra_files: dict[str, str] | None = None) -> bytes:
        """Package `agent.py` (and `design.json` for racing) into an AGX-compliant ZIP archive."""
        agent_bytes = agent_py.encode("utf-8")
        if len(agent_bytes) > 256 * 1024:
            raise ValueError(f"agent.py exceeds 256 KiB limit ({len(agent_bytes)} bytes).")

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("agent.py", agent_bytes)
            for rel_path, content in (extra_files or {}).items():
                clean_name = rel_path.lstrip("/")
                f_bytes = content.encode("utf-8")
                if len(f_bytes) > 256 * 1024:
                    raise ValueError(f"{clean_name} exceeds 256 KiB limit ({len(f_bytes)} bytes).")
                zf.writestr(clean_name, f_bytes)

        raw_zip = buf.getvalue()
        if len(raw_zip) > 64 * 1024 * 1024:
            raise ValueError("ZIP bundle exceeds 64 MiB AGX limit.")
        return raw_zip

    def submit_js_agent(
        self,
        competition_id: str,
        js_source: str,
        *,
        notes: str = "",
        max_poll_sec: float = 45.0,
    ) -> dict[str, Any]:
        """Submit QuickJS agent (`tank`, `poker`) using AGX's 2-phase idempotent admission protocol."""
        self._require_key()
        idem_key = str(uuid.uuid4())
        sha256_hex = hashlib.sha256(js_source.encode("utf-8")).hexdigest()
        body = {"source": js_source, "notes": notes[:1900]}
        headers = {"Idempotency-Key": idem_key}

        resp, status = self._request(
            "POST",
            f"/competitions/{urllib.parse.quote(competition_id)}/submissions",
            json_body=body,
            extra_headers=headers,
            auth=True,
        )
        if status == 201:
            return resp if isinstance(resp, dict) else {"status": "created", "raw": resp}

        # 202 Accepted -> poll submission-check until seed-0 smoke check finishes, then replay POST
        deadline = time.monotonic() + max_poll_sec
        while time.monotonic() < deadline:
            time.sleep(2.0)
            chk, _ = self._request(
                "GET",
                f"/competitions/{urllib.parse.quote(competition_id)}/submission-check?source_sha256={sha256_hex}",
                auth=True,
            )
            st = str((chk or {}).get("status", "")).lower()
            if st == "rejected" or st == "failed":
                raise RuntimeError(f"AGX seed-0 admission check rejected JS bot: {chk}")
            if st == "passed":
                final_resp, _ = self._request(
                    "POST",
                    f"/competitions/{urllib.parse.quote(competition_id)}/submissions",
                    json_body=body,
                    extra_headers=headers,
                    auth=True,
                )
                return final_resp if isinstance(final_resp, dict) else {"status": "passed", "raw": final_resp}

        raise TimeoutError("Timed out polling AGX JS submission-check.")

    def submit_python_bundle(
        self,
        *,
        game_id: str,
        competition_id: str,
        zip_bytes: bytes,
        agent_id: str | None = None,
        max_poll_sec: float = 60.0,
    ) -> dict[str, Any]:
        """Upload Python ZIP bundle, poll seed-0 admission check, and activate version."""
        self._require_key()
        resolved_agent_id = agent_id
        if not resolved_agent_id:
            ag_resp, _ = self._request(
                "POST",
                "/python-submissions/agents",
                json_body={"game_id": game_id},
                auth=True,
            )
            resolved_agent_id = str((ag_resp or {}).get("id") or (ag_resp or {}).get("agent_id") or "")
            if not resolved_agent_id:
                raise RuntimeError(f"Could not resolve Python agent_id for game '{game_id}': {ag_resp}")

        up_resp, _ = self._request(
            "POST",
            f"/python-submissions/agents/{urllib.parse.quote(resolved_agent_id)}/bundles",
            raw_body=zip_bytes,
            content_type="application/zip",
            extra_headers={"Idempotency-Key": str(uuid.uuid4())},
            auth=True,
        )
        sub_id = str((up_resp or {}).get("submission_id") or (up_resp or {}).get("id") or "")
        if not sub_id:
            raise RuntimeError(f"Bundle upload did not return submission_id: {up_resp}")

        deadline = time.monotonic() + max_poll_sec
        bundle_info: dict[str, Any] = {}
        while time.monotonic() < deadline:
            time.sleep(2.5)
            chk, _ = self._request(
                "GET",
                f"/python-submissions/bundles/{urllib.parse.quote(sub_id)}",
                auth=True,
            )
            bundle_info = chk if isinstance(chk, dict) else {}
            st = str(bundle_info.get("status", "")).lower()
            if st == "failed" or st == "rejected":
                raise RuntimeError(
                    f"AGX Python bundle check failed (fault={bundle_info.get('fault_code')}): {bundle_info}"
                )
            if st == "passed":
                break
        else:
            raise TimeoutError(f"Timed out waiting for Python bundle '{sub_id}' admission.")

        # Activate admitted version in competition
        act_resp, _ = self._request(
            "POST",
            f"/python-submissions/competitions/{urllib.parse.quote(competition_id)}/versions",
            json_body={"submission_id": sub_id},
            auth=True,
        )
        return {
            "agent_id": resolved_agent_id,
            "submission_id": sub_id,
            "bundle": bundle_info,
            "activation": act_resp,
        }

    def activate_previous_python_version(self, competition_id: str, submission_id: str) -> dict[str, Any]:
        """Atomic online rollback to a previously admitted Python bundle submission_id!"""
        self._require_key()
        resp, _ = self._request(
            "POST",
            f"/python-submissions/competitions/{urllib.parse.quote(competition_id)}/versions",
            json_body={"submission_id": submission_id},
            auth=True,
        )
        return resp if isinstance(resp, dict) else {"raw": resp}

    # ------------------------------------------------------------------
    # 3. `training.jsonl` NDJSON Trajectory Export & Telemetry Digest
    # ------------------------------------------------------------------
    @staticmethod
    def parse_training_ndjson(ndjson_text: str, *, job_id: str = "", game_id: str = "") -> MatchTelemetryDigest:
        """Parse AGX `training.jsonl` NDJSON stream into structured reflection telemetry."""
        decisions = 0
        faults = 0
        fault_samples: list[str] = []
        samples: list[dict[str, Any]] = []
        seat = 0
        rank: int | None = None
        score: float | None = None

        for raw_line in ndjson_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue

            rtype = str(row.get("type") or row.get("record_type") or "")
            if "seat" in row and isinstance(row["seat"], int):
                seat = row["seat"]

            if rtype == "metadata" or "game_id" in row and not game_id:
                game_id = str(row.get("game_id") or game_id)
            elif rtype == "outcome" or "rank" in row or "score" in row:
                if isinstance(row.get("rank"), int):
                    rank = row["rank"]
                if isinstance(row.get("score"), (int, float)):
                    score = float(row["score"])
            elif rtype == "decision" or "action" in row or "applied_action" in row:
                decisions += 1
                fault = row.get("fault")
                if fault:
                    faults += 1
                    if len(fault_samples) < 5:
                        fault_samples.append(str(fault)[:160])
                if len(samples) < 6:
                    samples.append(
                        {
                            "action": row.get("action"),
                            "applied_action": row.get("applied_action"),
                            "fault": fault,
                        }
                    )

        return MatchTelemetryDigest(
            job_id=job_id,
            game_id=game_id,
            seat=seat,
            total_decisions=decisions,
            fault_count=faults,
            fault_samples=fault_samples,
            rank=rank,
            score=score,
            sample_decisions=samples,
        )

    def export_training_trajectory(
        self,
        job_id: str,
        *,
        is_python: bool,
        seat: int | None = None,
        game_id: str = "",
    ) -> MatchTelemetryDigest:
        """Download `training.jsonl` (handling 202 async export polling) and parse telemetry."""
        self._require_key()
        seat_q = f"?seat={seat}" if seat is not None else ""
        path = (
            f"/python-submissions/jobs/{urllib.parse.quote(job_id)}/training.jsonl{seat_q}"
            if is_python
            else f"/jobs/{urllib.parse.quote(job_id)}/training.jsonl{seat_q or '?seat=0'}"
        )

        for _ in range(10):
            raw_text, status = self._request_text("GET", path, auth=True)
            if status == 200:
                return self.parse_training_ndjson(raw_text, job_id=job_id, game_id=game_id)
            if status == 202:
                time.sleep(2.0)
                continue
            break
        raise RuntimeError(f"Unable to export training.jsonl for job '{job_id}'.")

    # ------------------------------------------------------------------
    # HTTP Helpers
    # ------------------------------------------------------------------
    def _require_key(self) -> None:
        if not self.api_key:
            raise RuntimeError(
                "AGX_API_KEY is required for live code submission / private trajectory export. "
                "Log into https://agx.cool -> #/settings?section=api-key to generate one."
            )

    def _request_text(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        raw_body: bytes | None = None,
        content_type: str = "application/json",
        extra_headers: dict[str, str] | None = None,
        auth: bool = False,
        allow_404: bool = False,
    ) -> tuple[str, int]:
        url = f"{self.base_url}{path}"
        headers: dict[str, str] = {
            "Accept": "application/json, text/plain, application/x-ndjson, */*",
            "User-Agent": "EvoGit-Harness-AGXAdapter/1.0",
        }
        if auth and self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if extra_headers:
            headers.update(extra_headers)

        data_bytes: bytes | None = None
        if json_body is not None:
            data_bytes = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        elif raw_body is not None:
            data_bytes = raw_body
            headers["Content-Type"] = content_type

        req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return resp.read().decode("utf-8", errors="replace"), int(resp.status)
        except urllib.error.HTTPError as exc:
            if allow_404 and exc.code == 404:
                return "", 404
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"AGX HTTP {exc.code} on {method} {path}: {err_body}") from exc

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        raw_body: bytes | None = None,
        content_type: str = "application/json",
        extra_headers: dict[str, str] | None = None,
        auth: bool = False,
        allow_404: bool = False,
    ) -> tuple[Any, int]:
        txt, status = self._request_text(
            method,
            path,
            json_body=json_body,
            raw_body=raw_body,
            content_type=content_type,
            extra_headers=extra_headers,
            auth=auth,
            allow_404=allow_404,
        )
        if not txt.strip():
            return {}, status
        try:
            return json.loads(txt), status
        except json.JSONDecodeError:
            return {"text": txt}, status
