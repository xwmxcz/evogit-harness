"""Autonomous AGX Bot Evolution Runner sharing EvoGit-Harness's unified persistent memory.

Connects all 7 public AGX multiplayer games (and any dynamically discovered unseen
blind-season game) to `EvoGitHarness`:
1. Pulls live `rules_markdown` and starter `example_code` / Python templates from `agx.cool/api/v1`.
2. Retrieves cross-domain `META_PLAYBOOK`s, `WORLD_RULE`s, and `ANTI_PATTERN`s from `harness.memory`.
3. Synthesizes upgraded QuickJS / Python `act(obs)` bot code using the frozen foundation model.
4. Enforces `AGXLocalPreFlightValidator` (with automatic compiler/schema error self-repair)
   and local duplicate sparring against the official baseline before promotion.
5. Persists verified bots/ZIP bundles, updates shared cross-domain memory, and optionally
   submits & tracks `training.jsonl` online when `AGX_API_KEY` is present.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..evolution.harness import EvoGitHarness
from ..llm.client import extract_json_object
from ..types import MemoryKind
from .client import AGXArenaClient, AGXGameProfile, MatchTelemetryDigest
from .validator import AGXLocalPreFlightValidator, PreFlightReport

_CODE_FENCE_RE = re.compile(r"```(?:javascript|js|python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```(?!json\b)[a-zA-Z0-9_-]*\s*\n(.*?)```", re.DOTALL)
_JSON_FENCE_RE = re.compile(r"```json\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass
class AGXBotEvolutionResult:
    """Complete telemetry from evolving an AGX multiplayer game bot."""

    game_id: str
    title: str
    language: str
    rules_version: str
    competition_id: str
    preflight_ok: bool
    avg_act_ms: float
    max_action_bytes: int
    sparring_net_chips: float | None = None
    sparring_bb_per_100: float | None = None
    promoted_generation: int = 0
    rollbacks: int = 0
    saved_bot_path: str = ""
    saved_bundle_zip: str = ""
    online_submission: dict[str, Any] | None = None
    rationale: str = ""
    evolved_code_preview: str = ""
    rounds_log: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AGXBotEvolutionRunner:
    """Unattended bot synthesis, local pre-flight, sparring, and online submission loop."""

    def __init__(
        self,
        harness: EvoGitHarness,
        client: AGXArenaClient | None = None,
        validator: AGXLocalPreFlightValidator | None = None,
        artifact_dir: Path | None = None,
    ) -> None:
        self.harness = harness
        self.client = client or AGXArenaClient()
        self.validator = validator or AGXLocalPreFlightValidator()
        base_dir = artifact_dir or (
            (harness.state_dir / "agx_bots") if harness.state_dir else Path(".evogit_state/agx_bots")
        )
        self.artifact_dir = base_dir.resolve()
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def evolve_game(
        self,
        game_id: str,
        *,
        rounds: int = 1,
        submit_online: bool = False,
        prior_telemetry: MatchTelemetryDigest | None = None,
        profile_override: AGXGameProfile | None = None,
    ) -> AGXBotEvolutionResult:
        """Fetch live AGX game spec, evolve & validate bot across `rounds`, and persist/submit."""
        profile = profile_override or self.client.fetch_game_profile(game_id)
        domain_tag = f"agx_{profile.game_id}"
        self.harness.episode_counter += 1
        ep_idx = self.harness.episode_counter

        # Validate official starter code as Generation 0 safe fallback baseline
        best_code = profile.example_code.strip()
        extra_files = dict(profile.extra_template_files)
        base_report = self.validator.validate(
            profile.game_id,
            best_code,
            language=profile.language,
            extra_files=extra_files,
        )
        best_report = base_report
        promoted_gen = 0
        rollbacks = 0
        best_rationale = "Initialized from official AGX starter baseline."
        best_sparring: dict[str, Any] | None = None
        rounds_log: list[dict[str, Any]] = []

        for r_idx in range(1, max(1, rounds) + 1):
            memories = self.harness.memory.retrieve(
                f"AGX multiplayer {profile.game_id} {profile.title} strategy latency schema risk",
                domain_tag=domain_tag,
                current_episode=ep_idx,
                limit=6,
                scorer_fn=self.harness.meta_runtime.score_memory,
                is_unseen_domain=(self.harness.memory.count_by_kind(MemoryKind.WORLD_RULE, domain_tag=domain_tag) == 0),
            )
            mem_block = "\n".join(f"- [{m.kind.value.upper()}] {m.content}" for m in memories) or "(none yet)"

            telemetry_note = ""
            if prior_telemetry is not None:
                telemetry_note = (
                    f"\nRecent Online Match Telemetry (`training.jsonl`): rank={prior_telemetry.rank}, "
                    f"score={prior_telemetry.score}, faults={prior_telemetry.fault_count} "
                    f"({prior_telemetry.fault_samples})\n"
                )

            cand_code, rationale, world_rule, meta_rule = self._synthesize_candidate_bot(
                profile=profile,
                current_best_code=best_code,
                memory_block=mem_block,
                telemetry_note=telemetry_note,
                round_index=r_idx,
            )

            report = self.validator.validate(
                profile.game_id,
                cand_code,
                language=profile.language,
                extra_files=extra_files,
            )

            # One automatic compiler/schema self-repair pass if pre-flight fails
            if not report.ok:
                cand_code, rationale = self._repair_bot_code(
                    profile=profile,
                    broken_code=cand_code,
                    errors=report.errors,
                )
                report = self.validator.validate(
                    profile.game_id,
                    cand_code,
                    language=profile.language,
                    extra_files=extra_files,
                )

            if not report.ok:
                rollbacks += 1
                err_summary = "; ".join(report.errors)[:200]
                self.harness.memory.add(
                    MemoryKind.ANTI_PATTERN,
                    f"AGX `{profile.game_id}` pre-flight rejected mutation: {err_summary}",
                    domain_tag=domain_tag,
                    tags=["agx_preflight_guard", profile.game_id],
                    episode_index=ep_idx,
                    source_commit=self.harness.version_tree.head_id,
                    initial_utility=0.95,
                )
                rounds_log.append(
                    {"round": r_idx, "promoted": False, "preflight_ok": False, "errors": report.errors}
                )
                continue

            # Head-to-head duplicate sparring gate for Poker against official starter baseline
            sparring_info: dict[str, Any] | None = None
            if profile.game_id == "poker" and best_code:
                sparring_info = self.validator.spar_poker_duplicate(
                    cand_code,
                    profile.example_code.strip() or best_code,
                    duplicate_deals=24,
                )
                prev_best_chips = (
                    float(best_sparring["net_chips"])
                    if (best_sparring and best_sparring.get("ok"))
                    else 0.0
                )
                cand_chips = float(sparring_info.get("net_chips", 0.0))
                if sparring_info.get("ok") and (cand_chips < 0.0 or cand_chips < prev_best_chips):
                    rollbacks += 1
                    self.harness.memory.add(
                        MemoryKind.ANTI_PATTERN,
                        f"AGX poker candidate ({cand_chips:+.0f} chips vs baseline, prev_best={prev_best_chips:+.0f}) underperformed ({rationale[:80]}); reverted.",
                        domain_tag=domain_tag,
                        tags=["agx_sparring_rollback", "poker"],
                        episode_index=ep_idx,
                        source_commit=self.harness.version_tree.head_id,
                        initial_utility=0.94,
                    )
                    rounds_log.append(
                        {
                            "round": r_idx,
                            "promoted": False,
                            "preflight_ok": True,
                            "sparring": sparring_info,
                            "reason": f"Underperformed champion in duplicate sparring ({cand_chips:+.0f} < {max(0.0, prev_best_chips):+.0f})",
                        }
                    )
                    continue

            # Candidate passed Pre-Flight + Sparring -> Promote & update shared cross-domain memory!
            best_code = cand_code
            best_report = report
            best_rationale = rationale
            best_sparring = sparring_info
            promoted_gen = r_idx

            if world_rule:
                self.harness.memory.add(
                    MemoryKind.WORLD_RULE,
                    world_rule,
                    domain_tag=domain_tag,
                    tags=["agx_game", profile.game_id],
                    episode_index=ep_idx,
                    source_commit=self.harness.version_tree.head_id,
                    initial_utility=0.80,
                )
            if meta_rule:
                self.harness.memory.add(
                    MemoryKind.META_PLAYBOOK,
                    meta_rule,
                    domain_tag="*",
                    tags=["cross_domain", "agx_transfer"],
                    episode_index=ep_idx,
                    source_commit=self.harness.version_tree.head_id,
                    initial_utility=0.78,
                )

            rounds_log.append(
                {
                    "round": r_idx,
                    "promoted": True,
                    "preflight_ok": True,
                    "avg_act_ms": report.avg_act_ms,
                    "sparring": sparring_info,
                    "rationale": rationale,
                }
            )

        # Persist verified bot artifact & Python ZIP bundle if applicable
        ext = "js" if profile.language == "javascript" else "py"
        bot_path = self.artifact_dir / f"{profile.game_id}_agent.{ext}"
        bot_path.write_text(best_code, encoding="utf-8")

        zip_path_str = ""
        zip_bytes: bytes | None = None
        if profile.language == "python":
            zip_bytes = self.client.build_python_bundle_zip(best_code, extra_files=extra_files)
            zip_file = self.artifact_dir / f"{profile.game_id}_bundle.zip"
            zip_file.write_bytes(zip_bytes)
            zip_path_str = str(zip_file)

        online_res: dict[str, Any] | None = None
        if submit_online and best_report.ok:
            if not profile.competition_id:
                raise RuntimeError(f"No open competition_id resolved for AGX game '{profile.game_id}'.")
            if profile.language == "javascript":
                online_res = self.client.submit_js_agent(
                    profile.competition_id,
                    best_code,
                    notes=f"EvoGit-Harness gen={promoted_gen}: {best_rationale[:240]}",
                )
            elif zip_bytes is not None:
                online_res = self.client.submit_python_bundle(
                    game_id=profile.game_id,
                    competition_id=profile.competition_id,
                    zip_bytes=zip_bytes,
                )

        return AGXBotEvolutionResult(
            game_id=profile.game_id,
            title=profile.title,
            language=profile.language,
            rules_version=profile.rules_version,
            competition_id=profile.competition_id,
            preflight_ok=best_report.ok,
            avg_act_ms=best_report.avg_act_ms,
            max_action_bytes=best_report.max_action_bytes,
            sparring_net_chips=(
                float(best_sparring["net_chips"])
                if (best_sparring and best_sparring.get("ok"))
                else None
            ),
            sparring_bb_per_100=(
                round(float(best_sparring["bb_per_100"]), 2)
                if (best_sparring and best_sparring.get("ok"))
                else None
            ),
            promoted_generation=promoted_gen,
            rollbacks=rollbacks,
            saved_bot_path=str(bot_path),
            saved_bundle_zip=zip_path_str,
            online_submission=online_res,
            rationale=best_rationale,
            evolved_code_preview=best_code[:1200],
            rounds_log=rounds_log,
        )

    def _synthesize_candidate_bot(
        self,
        *,
        profile: AGXGameProfile,
        current_best_code: str,
        memory_block: str,
        telemetry_note: str,
        round_index: int,
    ) -> tuple[str, str, str, str]:
        entry_req = (
            "Global `function act(observation)` in pure QuickJS ES2020 (NO Node/browser APIs, NO imports)."
            if profile.language == "javascript"
            else "`def act(observation):` (and optional `def init(context):`) in Python 3.12 stdlib + optional numpy (NO network/fs/subprocess/pickle)."
        )
        rules_excerpt = profile.rules_markdown[:6000]
        starter_excerpt = current_best_code[:10000]

        lang_fence = "javascript" if profile.language == "javascript" else "python"
        messages = [
            {
                "role": "system",
                "content": (
                    f"You are the AGX Arena Bot Synthesizer inside EvoGit-Harness (Generation {round_index}). "
                    f"Target Game: `{profile.game_id}` ({profile.title}, rules={profile.rules_version}, lang={profile.language}).\n"
                    f"Required Entrypoint: {entry_req}\n"
                    "STRICT CONSTRAINTS:\n"
                    "1. Execution must be ultra-fast (<15ms per `act` call, O(N) simple heuristics, zero heavy search loops).\n"
                    "2. Output action dict/JSON MUST strictly match the official schema with NO extra illegal keys.\n"
                    "3. If the baseline starts with a `# METHOD STATEMENT ... # END` or `/* METHOD ... END */` header block, keep a valid header block at the top.\n"
                    "4. Improve tactical decision quality (pot-odds/position/hand-equity/continuation-betting in poker, survival/positioning/resource efficiency in tactical games) over the starter code.\n"
                    "5. Keep the complete output file concise (<180 lines, minimal comments) and ALWAYS close the final ``` code fence.\n\n"
                    "OUTPUT FORMAT (use two fenced blocks so code never needs JSON string escaping):\n"
                    "```json\n"
                    '{"rationale": "<concise tactical upgrade>", "world_rule": "<1 verified game mechanic>", "meta_playbook": "<1 cross-domain strategy principle>"}\n'
                    "```\n"
                    f"```{lang_fence}\n"
                    "<complete runnable bot source code>\n"
                    "```"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"## Shared Cross-Domain Memory & Guardrails\n{memory_block}\n"
                    f"{telemetry_note}\n"
                    f"## Official Live Game Rules (`agx.cool`)\n{rules_excerpt}\n\n"
                    f"## Current Champion Bot Source (Beat or improve this policy)\n```{lang_fence}\n{starter_excerpt}\n```"
                ),
            },
        ]

        resp = self.harness.backend.complete(messages, temperature=0.25, max_tokens=4096, json_mode=False)
        raw = resp.content or ""

        # 1. Preferred dual-fence extraction (zero JSON escaping corruption on multi-hundred-line bots)
        code_match = _CODE_FENCE_RE.search(raw) or _ANY_FENCE_RE.search(raw)
        json_match = _JSON_FENCE_RE.search(raw)
        if code_match:
            extracted_code = code_match.group(1).strip()
            meta: dict[str, Any] = {}
            if json_match:
                try:
                    meta = extract_json_object(json_match.group(1))
                except Exception:
                    meta = {}
            else:
                try:
                    meta = extract_json_object(raw[: code_match.start()])
                except Exception:
                    meta = {}
            if extracted_code:
                return (
                    extracted_code,
                    str(meta.get("rationale") or "Synthesized fenced tactical bot upgrade.").strip(),
                    str(meta.get("world_rule") or "").strip(),
                    str(meta.get("meta_playbook") or "").strip(),
                )

        # 2. Backwards-compatible pure JSON `{"code": "..."}` fallback
        try:
            data = extract_json_object(raw)
            code = str(data.get("code") or "").strip()
            m = _CODE_FENCE_RE.search(code) or _ANY_FENCE_RE.search(code)
            if m:
                code = m.group(1).strip()
            return (
                code or current_best_code,
                str(data.get("rationale") or "Synthesized tactical bot upgrade.").strip(),
                str(data.get("world_rule") or "").strip(),
                str(data.get("meta_playbook") or "").strip(),
            )
        except Exception:
            return current_best_code, "Fallback to current baseline after parse failure.", "", ""

    def _repair_bot_code(
        self,
        *,
        profile: AGXGameProfile,
        broken_code: str,
        errors: list[str],
    ) -> tuple[str, str]:
        lang_fence = "javascript" if profile.language == "javascript" else "python"
        messages = [
            {
                "role": "system",
                "content": (
                    f"Fix the {profile.language} AGX `{profile.game_id}` bot so it passes Pre-Flight Validation. "
                    f"Output the complete fixed source code inside a ```{lang_fence} ... ``` code block."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Pre-Flight Errors:\n{json.dumps(errors, ensure_ascii=False)}\n\n"
                    f"Broken Code:\n```{lang_fence}\n{broken_code[:3800]}\n```"
                ),
            },
        ]
        try:
            resp = self.harness.backend.complete(messages, temperature=0.05, max_tokens=3200, json_mode=False)
            raw = resp.content or ""
            m = _CODE_FENCE_RE.search(raw) or _ANY_FENCE_RE.search(raw)
            if m and m.group(1).strip():
                return m.group(1).strip(), "Auto-repaired pre-flight error."
            data = extract_json_object(raw)
            fixed = str(data.get("code") or "").strip()
            return fixed or broken_code, str(data.get("rationale") or "Repaired pre-flight error.")
        except Exception:
            return broken_code, "Repair pass skipped."
