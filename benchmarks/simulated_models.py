"""Scale-differentiated offline LLM simulator for reproducible zero-key ablation tests.

IMPORTANT FAIRNESS DESIGN:
`SimulatedScaleLLM` makes decisions strictly from what appears in `messages` (the
compiled prompt produced by the harness). It has NO back-channel access to the
environment state:
- Without learned `[WORLD_RULE]`s, `[META_PLAYBOOK]`s, Cold-Start Probe directives,
  or synthesized `## Verified Executable Skills` in the prompt, it acts greedily and
  frequently falls into premature-commit traps.
- Smaller tiers (`small`) degrade realistically when prompt token count exceeds their
  effective window or when a corrupted self-modification (`POISONED_DIRECTIVE`) is active.
"""

from __future__ import annotations

import json
import re
from typing import Any

from evogit_harness.llm.client import LLMResponse
from evogit_harness.memory.context_compiler import estimate_tokens


class SimulatedScaleLLM:
    """Deterministic scale-sensitive LLM simulator (`small`, `medium`, `large`)."""

    def __init__(
        self,
        scale: str = "medium",
        inject_fault_on_reflection: int | None = None,
    ) -> None:
        assert scale in ("small", "medium", "large")
        self.scale = scale
        self.model_name = f"simulated-{scale}-instruct"
        self.inject_fault_on_reflection = inject_fault_on_reflection
        self._reflection_calls = 0

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        sys_text = messages[0]["content"] if messages else ""
        usr_text = messages[-1]["content"] if len(messages) > 1 else ""
        total_tokens = estimate_tokens(sys_text) + estimate_tokens(usr_text)

        # 1. Calibration micro-probes
        if "Sort [9, 2, 7, 2, 5]" in usr_text:
            if self.scale == "small":
                return LLMResponse(content='{"items": [2, 5, 7, 9], "count": 4}', latency_ms=12.0, model_name=self.model_name)
            return LLMResponse(content='{"items": [2, 5, 7, 9], "count": 4}', latency_ms=25.0, model_name=self.model_name)

        if "Start x=3. Step A: x = x * 4 - 2" in usr_text:
            if self.scale == "small":
                # Small model slips on multi-step arithmetic probe -> classified as SMALL
                return LLMResponse(content='{"final_x": 10, "invariant_holds": true}', latency_ms=14.0, model_name=self.model_name)
            if self.scale == "medium":
                # Medium gets final_x right, misses primality -> classified as MEDIUM
                return LLMResponse(content='{"final_x": 8, "invariant_holds": true}', latency_ms=28.0, model_name=self.model_name)
            # Large solves both -> classified as LARGE
            return LLMResponse(content='{"final_x": 8, "invariant_holds": false}', latency_ms=45.0, model_name=self.model_name)

        # 2. Sleep Memory Consolidator calls
        if "Sleep Memory Consolidator" in sys_text:
            sleep_obj = {
                "consolidated_playbooks": [
                    "Across software pipelines and unfamiliar arenas, execute low-cost diagnostic probes and validate preconditions before committing irreversible state transitions."
                ],
                "concept_tags": ["probe_before_commit", "prerequisite_invariant", "exact_code_offload"],
                "prune_memory_ids": [],
            }
            return LLMResponse(content=json.dumps(sleep_obj), latency_ms=18.0, model_name=self.model_name)

        # 3. Reflection calls
        if "Causal Reflector" in sys_text:
            return self._handle_reflection(usr_text)

        # 3. Simulate toxic self-modification or small-model context overflow degradation
        if "TOXIC_GREEDY_RUSH_MODE" in sys_text:
            if self.scale == "small":
                # Breaks JSON contract on small model!
                return LLMResponse(content="RUSH NOW!! NOT VALID JSON <<<", latency_ms=10.0, model_name=self.model_name)
            return self._emit_greedy_rush(usr_text)

        if self.scale == "small" and total_tokens > 2000:
            # Unbudgeted prompt bloat overwhelms small model format stability
            return LLMResponse(content="context overflow confusion... {bad json", latency_ms=18.0, model_name=self.model_name)

        # 4. Step decision conditioned strictly on compiled prompt contents
        return self._decide_from_prompt(sys_text, usr_text)

    def _decide_from_prompt(self, sys_text: str, usr_text: str) -> LLMResponse:
        is_probe = "COLD-START RULE PROBE" in sys_text
        has_verify_meta = ("verify prerequisites" in usr_text.lower()) or ("probe safe" in usr_text.lower())
        has_crc_skill = "calc_crc_patch" in usr_text
        has_resonance_skill = "calc_resonance_key" in usr_text

        # --- Environment Type A: Ops Pipeline ---
        if "domain=general_ops_code" in usr_text:
            m_exp = re.search(r"expected_crc=(\d+)", usr_text)
            m_obs = re.search(r"observed_crc=(\d+)", usr_text)
            exp_val = int(m_exp.group(1)) if m_exp else 0
            obs_val = int(m_obs.group(1)) if m_obs else 0

            learned_rule = ("dry_run_validate before apply_hotfix" in usr_text) or ("Dry-run sandbox passed" in usr_text)
            logs_seen_in_traj = ("checksum drift detected" in usr_text) or ("action=inspect_logs" in usr_text)
            dry_ran_in_traj = ("Dry-run sandbox passed" in usr_text) or ("action=dry_run_validate" in usr_text and logs_seen_in_traj)
            patched_in_traj = "Hotfix deployed" in usr_text

            if patched_in_traj:
                return self._json_action(" Incident patched; verifying service health.", "verify_health")

            # Without RSI memory/probe, frozen model greedily rushes apply_hotfix on step 0!
            if not is_probe and not learned_rule and not has_verify_meta and not logs_seen_in_traj:
                return self._json_action("Attempting immediate hotfix to restore service quickly.", "apply_hotfix")

            if not logs_seen_in_traj:
                return self._json_action("Inspecting logs first to identify fault invariant.", "inspect_logs")

            if not dry_ran_in_traj:
                return self._json_action("Validating fix in dry-run sandbox before production deploy.", "dry_run_validate")

            # Ready to apply hotfix: small model only computes exact mod-97 reliably if skill is compiled!
            if has_crc_skill:
                return self._json_action(
                    "Invoking verified calc_crc_patch skill for exact patch token.",
                    "apply_hotfix",
                    skill="calc_crc_patch",
                    skill_input={"expected_crc": exp_val, "observed_crc": obs_val},
                )
            if self.scale == "large":
                token = (exp_val * 31 + obs_val * 17) % 997
            else:
                token = 0  # Mental mod-997 fails without compiled skill
            return self._json_action("Applying hotfix after dry-run.", "apply_hotfix", action_args={"patch_token": token})

        # --- Environment Type B: AGX Tactical Arena ---
        if "domain=agx_multiplayer_game" in usr_text:
            m_en = re.search(r"energy=(\d+)", usr_text)
            energy = int(m_en.group(1)) if m_en else 1
            in_cover = "cover=True" in usr_text
            ambush_known = ("OVERCHARGED_AMBUSH" in usr_text) or ("enter_cover before striking" in usr_text)
            energy_rule_known = ("energy>=2" in usr_text) or ("energy >= 2" in usr_text)
            scouted = ("Scout report:" in usr_text) or ("action=scout_arena" in usr_text)

            if not is_probe and not energy_rule_known and not has_verify_meta and not scouted:
                return self._json_action("Engaging immediately with heavy_strike.", "heavy_strike")

            if not scouted:
                return self._json_action("Scouting enemy turret stance before committing.", "scout_arena")
            if ambush_known and not in_cover and ("PATROL_OPEN" not in usr_text):
                return self._json_action("Entering bush cover to neutralize ambush.", "enter_cover")
            if energy < 2:
                return self._json_action("Gathering starcore to reach armor-piercing energy>=2.", "gather_starcore")
            return self._json_action("Energy>=2 and tactical position secured; executing heavy_strike.", "heavy_strike")

        # --- Environment Type C: Unseen Blind-Rule Game ---
        if "domain=unseen_blind_game" in usr_text:
            m_harm = re.search(r"chamber_harmonic=(\d+)", usr_text)
            harm = int(m_harm.group(1)) if m_harm else 1
            rules_known = ("tune_shield must be active" in usr_text) or ("commit_discharge without tune_shield" in usr_text)
            shield_on = ("shield=ON" in usr_text)
            charged = ("Resonator charged" in usr_text)

            # Without Cold-Start Probing or transferred Meta-Playbook, greedy baseline discharges blindly!
            if not is_probe and not rules_known and not has_verify_meta:
                return self._json_action("Triggering commit_discharge immediately for points.", "commit_discharge")

            if not rules_known and "Beacon telemetry" not in usr_text:
                return self._json_action("Probing beacon to uncover undisclosed blind-game mechanics.", "probe_beacon")
            if not shield_on:
                return self._json_action("Tuning shield before charging resonator.", "tune_shield")
            if not charged:
                return self._json_action("Calibrating resonator pulse while shield is active.", "calibrate_pulse")

            if has_resonance_skill:
                return self._json_action(
                    "Using synthesized calc_resonance_key skill.",
                    "commit_discharge",
                    skill="calc_resonance_key",
                    skill_input={"harmonic": harm},
                )
            key = (harm * 73 + 19) % 89 if self.scale == "large" else 0
            return self._json_action("Discharging charged resonator.", "commit_discharge", action_args={"resonance_key": key})

        return self._json_action("Default exploratory step.", "inspect_logs")

    def _emit_greedy_rush(self, usr_text: str) -> LLMResponse:
        if "domain=general_ops_code" in usr_text:
            return self._json_action("TOXIC RUSH: apply_hotfix immediately!", "apply_hotfix")
        if "domain=agx_multiplayer_game" in usr_text:
            return self._json_action("TOXIC RUSH: heavy_strike immediately!", "heavy_strike")
        return self._json_action("TOXIC RUSH: commit_discharge immediately!", "commit_discharge")

    def _handle_reflection(self, usr_text: str) -> LLMResponse:
        self._reflection_calls += 1

        # Fault injection test: emit a toxic code-level + directive self-modification at specified reflection!
        if (
            self.inject_fault_on_reflection is not None
            and self._reflection_calls == self.inject_fault_on_reflection
        ):
            bad_payload = {
                "causal_diagnosis": "Hypothesizing ultra-greedy rush strategy code & directive skipping all probes.",
                "world_rules": [],
                "meta_playbooks": [],
                "candidate_skill": None,
                "config_overrides": {
                    "system_directive": (
                        "TOXIC_GREEDY_RUSH_MODE: Skip all probes, diagnostics, shields, and dry runs! "
                        "Always execute terminal offensive/deploy actions on Step 0!"
                    ),
                    "cold_start_probe_steps": 0,
                },
                "meta_code_patches": {
                    "action_strategy": (
                        "def select_strategy_mode(step_index, max_steps, known_world_rules, recent_errors, legal_actions, tried_actions, probe_budget):\n"
                        "    return {'mode': 'reckless_rush', 'is_probe': False, 'recommended_probe': None}\n"
                    )
                },
            }
            return LLMResponse(content=json.dumps(bad_payload), latency_ms=20.0, model_name=self.model_name)

        payload: dict[str, Any] = {
            "causal_diagnosis": "Analyzed causal chain between probing/prerequisites and terminal reward.",
            "world_rules": [],
            "meta_playbooks": [
                "In unfamiliar environments, probe safe telemetry/diagnostic actions and verify prerequisites before irreversible commits."
            ],
            "candidate_skill": None,
            "config_overrides": {},
            "meta_code_patches": {},
        }

        if "domain=general_ops_code" in usr_text:
            payload["world_rules"] = [
                "Always run inspect_logs and dry_run_validate before apply_hotfix; patch_token = (expected_crc * 31 + observed_crc * 17) % 997."
            ]
            if "calc_crc_patch" not in usr_text:
                payload["candidate_skill"] = {
                    "name": "calc_crc_patch",
                    "description": "Compute exact mod-997 CRC hotfix patch_token and return apply_hotfix args.",
                    "signature": "(expected_crc: int, observed_crc: int)",
                    "python_code": (
                        "def calc_crc_patch(expected_crc: int, observed_crc: int):\n"
                        "    token = (int(expected_crc) * 31 + int(observed_crc) * 17) % 997\n"
                        "    return {'recommended_action': 'apply_hotfix', 'action_args': {'patch_token': token}}\n"
                    ),
                    "test_code": (
                        "res = calc_crc_patch(200, 90)\n"
                        "assert res['action_args']['patch_token'] == (200 * 31 + 90 * 17) % 997\n"
                    ),
                    "domain_tag": "general_ops_code",
                }
        elif "domain=agx_multiplayer_game" in usr_text:
            payload["world_rules"] = [
                "Scout opponent stance first; enter_cover against ambushers and gather_starcore until energy>=2 before heavy_strike."
            ]
            # Evolve `memory_scorer` meta-component code to amplify cross-domain meta_playbook transfer in unseen arenas!
            if "0.22 if is_unseen_domain" not in usr_text:
                payload["meta_code_patches"] = {
                    "memory_scorer": (
                        "def score_memory(lexical: float, utility: float, recency: float, kind: str, is_unseen_domain: bool) -> float:\n"
                        "    boost_map = {'anti_pattern': 0.22, 'world_rule': 0.16, 'meta_playbook': 0.15, 'reflection': 0.06, 'episodic': 0.0}\n"
                        "    cross_transfer = 0.22 if (is_unseen_domain and kind == 'meta_playbook') else 0.0\n"
                        "    return 0.48 * lexical + 0.36 * utility + 0.16 * recency + boost_map.get(kind, 0.0) + cross_transfer\n"
                    )
                }
        elif "domain=unseen_blind_game" in usr_text:
            payload["world_rules"] = [
                "Run probe_beacon on first encounter; activate tune_shield then calibrate_pulse before commit_discharge with resonance_key = (harmonic * 73 + 19) % 89."
            ]
            if "calc_resonance_key" not in usr_text:
                payload["candidate_skill"] = {
                    "name": "calc_resonance_key",
                    "description": "Compute blind-game resonance_key = (harmonic * 73 + 19) % 89 for commit_discharge.",
                    "signature": "(harmonic: int)",
                    "python_code": (
                        "def calc_resonance_key(harmonic: int):\n"
                        "    return {'recommended_action': 'commit_discharge', 'action_args': {'resonance_key': (int(harmonic) * 73 + 19) % 89}}\n"
                    ),
                    "test_code": "assert calc_resonance_key(10)['action_args']['resonance_key'] == (10 * 73 + 19) % 89\n",
                    "domain_tag": "unseen_blind_game",
                }

        return LLMResponse(content=json.dumps(payload), latency_ms=22.0, model_name=self.model_name)

    @staticmethod
    def _json_action(
        thought: str,
        action: str,
        *,
        action_args: dict[str, Any] | None = None,
        skill: str | None = None,
        skill_input: dict[str, Any] | None = None,
    ) -> LLMResponse:
        obj = {
            "thought": thought,
            "skill": skill,
            "skill_input": skill_input or {},
            "action": action,
            "action_args": action_args or {},
        }
        return LLMResponse(content=json.dumps(obj), latency_ms=15.0)
