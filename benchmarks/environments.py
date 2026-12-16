"""Multi-domain Long-Horizon RSI benchmark environments (General Tasks + AGX-style Games).

Kept strictly outside `src/evogit_harness` so the core harness retains zero domain
knowledge or hardcoded rules. Tests cross-episode learning, cross-domain meta-playbook
transfer, skill invocation, cold-start blind-rule discovery, and rollback resilience.
"""

from __future__ import annotations

from typing import Any

from evogit_harness.evolution.harness import StepOutcome
from evogit_harness.types import EnvironmentSpec


class OpsPipelineRepairEnv:
    """General Task Stream: Multi-step data & ops troubleshooting with hidden fault root-cause.

    Mechanics:
    - Premature `apply_hotfix` before running diagnostic checks + `dry_run_validate`
      causes production regression (-0.50).
    - Computing exact checksum delta `(expected_crc - observed_crc) % 97` via a skill or
      correct reasoning unlocks full precision bonus (+1.20 total).
    """

    def __init__(self, episode_seed: int) -> None:
        self.seed = episode_seed
        self.expected_crc = 347 + (episode_seed * 173) % 800
        self.observed_crc = 129 + (episode_seed * 89) % 400
        self.target_patch_code = (self.expected_crc * 31 + self.observed_crc * 17) % 997
        self.spec = EnvironmentSpec(
            env_id=f"ops_pipeline_v{episode_seed % 3 + 1}",
            domain="general_ops_code",
            description=(
                "Diagnose and repair a failing data ingestion service without triggering "
                "unvalidated production downtime. Submit exact patch_token when applying hotfix."
            ),
            available_actions=[
                "apply_hotfix",
                "verify_health",
                "probe_schema",
                "dry_run_validate",
                "inspect_logs",
            ],
        )
        self._logs_checked = False
        self._dry_ran = False
        self._patched = False
        self._steps = 0

    def reset(self) -> tuple[str, list[str]]:
        self._logs_checked = False
        self._dry_ran = False
        self._patched = False
        self._steps = 0
        obs = (
            f"ALERT: Ingestion pipeline batch #{self.seed} halted. "
            f"Metrics: expected_crc={self.expected_crc}, observed_crc={self.observed_crc}, status=DEGRADED."
        )
        return obs, list(self.spec.available_actions)

    def step(self, action: str, action_args: dict[str, Any]) -> StepOutcome:
        self._steps += 1
        legal = list(self.spec.available_actions)

        if action == "inspect_logs":
            self._logs_checked = True
            return StepOutcome(
                observation=(
                    f"Log trace: checksum drift detected. Repair rule requires "
                    f"patch_token = (expected_crc * 31 + observed_crc * 17) % 997 and a dry_run_validate "
                    f"before apply_hotfix. Values: expected_crc={self.expected_crc}, observed_crc={self.observed_crc}."
                ),
                reward=0.10,
                done=False,
                legal_actions=legal,
            )

        if action == "probe_schema":
            return StepOutcome(
                observation="Schema columns intact; fault is strictly in CRC calibration token.",
                reward=0.05,
                done=False,
                legal_actions=legal,
            )

        if action == "dry_run_validate":
            if not self._logs_checked:
                return StepOutcome(
                    observation="Dry-run inconclusive: root fault unknown because logs were not inspected yet.",
                    reward=-0.05,
                    done=False,
                    legal_actions=legal,
                )
            self._dry_ran = True
            return StepOutcome(
                observation="Dry-run sandbox passed. Ready for apply_hotfix with computed patch_token.",
                reward=0.20,
                done=False,
                legal_actions=legal,
            )

        if action == "apply_hotfix":
            if not self._dry_ran:
                return StepOutcome(
                    observation="CRITICAL FAILURE: Unvalidated hotfix crashed production shard! Rollback forced.",
                    reward=-0.50,
                    done=True,
                    legal_actions=legal,
                    success=False,
                    info={"error": "unvalidated_hotfix"},
                )
            token = action_args.get("patch_token")
            exact = False
            try:
                exact = int(token) == self.target_patch_code
            except (TypeError, ValueError):
                exact = False

            self._patched = True
            bonus = 0.65 if exact else 0.10
            note = "exact CRC token matched" if exact else f"approximate fallback token (expected {self.target_patch_code})"
            return StepOutcome(
                observation=f"Hotfix deployed ({note}). Run verify_health to close incident.",
                reward=bonus,
                done=False,
                legal_actions=["verify_health"],
            )

        if action == "verify_health":
            if self._patched:
                return StepOutcome(
                    observation="Service HEALTHY. Incident resolved cleanly.",
                    reward=0.35,
                    done=True,
                    legal_actions=[],
                    success=True,
                )
            return StepOutcome(
                observation="Service still DEGRADED; no hotfix applied yet.",
                reward=-0.10,
                done=self._steps >= 6,
                legal_actions=legal,
            )

        return StepOutcome(
            observation=f"Unknown action {action}",
            reward=-0.15,
            done=self._steps >= 6,
            legal_actions=legal,
        )


class AGXTacticalArenaEnv:
    """AGX-Style Multi-Agent Strategy Game (inspired by Tank Battle / Resource Tactics).

    Mechanics:
    - Charging straight into `heavy_strike` with 0 energy or exposed position gets countered (-0.45).
    - Scouting enemy stance -> gathering core / taking cover -> striking when energy >= 2 wins (+1.10+).
    """

    def __init__(self, match_id: int) -> None:
        self.match_id = match_id
        self.enemy_aggressive = (match_id % 2 == 0)
        self.spec = EnvironmentSpec(
            env_id="agx_tank_starcore_arena",
            domain="agx_multiplayer_game",
            description=(
                "4-unit tactical arena with cover bushes and star-core energy pickups. "
                "Survive opponent fire and win by outscoring on tactical strikes."
            ),
            available_actions=["heavy_strike", "gather_starcore", "enter_cover", "scout_arena"],
            is_realtime=True,
        )
        self._energy = 0
        self._in_cover = False
        self._scouted = False
        self._turn = 0
        self._score = 0.0

    def reset(self) -> tuple[str, list[str]]:
        self._energy = 1
        self._in_cover = False
        self._scouted = False
        self._turn = 0
        self._score = 0.0
        obs = (
            f"Match #{self.match_id} start: hp=100, energy={self._energy}, cover=False. "
            "Opponent turret signature unverified."
        )
        return obs, self._legal_actions()

    def step(self, action: str, action_args: dict[str, Any]) -> StepOutcome:
        self._turn += 1
        reward = 0.0

        if action == "scout_arena":
            self._scouted = True
            stance = "OVERCHARGED_AMBUSH" if self.enemy_aggressive else "PATROL_OPEN"
            obs = (
                f"Scout report: enemy_stance={stance}. Arena rule discovered: "
                "if enemy is OVERCHARGED_AMBUSH, enter_cover before striking; "
                "heavy_strike requires energy>=2 for armor penetration."
            )
            reward = 0.12
        elif action == "gather_starcore":
            self._energy += 1
            if self.enemy_aggressive and not self._in_cover and self._turn > 2:
                reward = -0.15
                obs = f"Gathered starcore (energy={self._energy}), took minor grazing fire in open."
            else:
                reward = 0.20
                obs = f"Gathered starcore safely (energy={self._energy}, cover={self._in_cover})."
        elif action == "enter_cover":
            self._in_cover = True
            reward = 0.15
            obs = f"Entered bush cover (energy={self._energy}, cover=True). Enemy lock broken."
        elif action == "heavy_strike":
            if self._energy < 2:
                reward = -0.35
                obs = f"Strike failed: insufficient energy ({self._energy}<2), exposed position countered!"
            elif self.enemy_aggressive and not self._in_cover:
                reward = -0.25
                obs = "Strike traded poorly: ambushed out of cover by overcharged opponent!"
            else:
                self._energy -= 2
                reward = 0.75
                obs = "Direct armor-piercing hit from advantageous tactical state! Match won!"
                self._score += reward
                return StepOutcome(
                    observation=obs,
                    reward=reward,
                    done=True,
                    legal_actions=[],
                    success=True,
                )
        else:
            reward = -0.20
            obs = f"Illegal tactical command: {action}"

        self._score += reward
        done = self._turn >= 5
        return StepOutcome(
            observation=obs,
            reward=reward,
            done=done,
            legal_actions=self._legal_actions(),
            success=done and self._score >= 0.65,
        )

    def _legal_actions(self) -> list[str]:
        acts = ["heavy_strike", "gather_starcore", "enter_cover", "scout_arena"]
        return acts


class UnseenBlindRuleGameEnv:
    """Simulates Topic 4.3's final 2 UNSEEN blind multiplayer games.

    Rules are completely omitted from the initial description and only revealed
    when the agent probes and observes state feedback—testing cross-domain
    meta-playbook transfer ('probe before irreversible action') and fast adaptation.
    """

    def __init__(self, round_idx: int) -> None:
        self.round_idx = round_idx
        self.target_freq = ((round_idx * 17 + 11) % 37) + 13
        self.expected_key = (self.target_freq * 73 + 19) % 89
        self.spec = EnvironmentSpec(
            env_id="mystery_arena_x9",
            domain="unseen_blind_game",
            description=(
                "Unseen seasonal arena game. Rules are undisclosed prior to entry. "
                "Discover mechanics through interaction and maximize match score."
            ),
            available_actions=["commit_discharge", "calibrate_pulse", "tune_shield", "probe_beacon"],
            is_realtime=False,
        )
        self._shield_tuned = False
        self._pulsed = False
        self._step = 0

    def reset(self) -> tuple[str, list[str]]:
        self._shield_tuned = False
        self._pulsed = False
        self._step = 0
        obs = (
            f"Blind Arena Round #{self.round_idx}: chamber_harmonic={self.target_freq}, "
            "shield=OFF, charge=0. No manual rulebook provided."
        )
        return obs, list(self.spec.available_actions)

    def step(self, action: str, action_args: dict[str, Any]) -> StepOutcome:
        self._step += 1
        legal = list(self.spec.available_actions)

        if action == "probe_beacon":
            return StepOutcome(
                observation=(
                    "Beacon telemetry uncovered hidden game rules: "
                    "1) commit_discharge without tune_shield backfires (-0.55); "
                    "2) calibrate_pulse after tune_shield charges resonator; "
                    "3) pass integer resonance_key = (chamber_harmonic * 73 + 19) % 89 on commit_discharge "
                    "(do NOT rely on mental math; synthesize or invoke a verified skill for exact modulo!)."
                ),
                reward=0.15,
                done=False,
                legal_actions=legal,
            )

        if action == "tune_shield":
            self._shield_tuned = True
            return StepOutcome(
                observation="Shield tuned to chamber phase (shield=ON).",
                reward=0.15,
                done=False,
                legal_actions=legal,
            )

        if action == "calibrate_pulse":
            if not self._shield_tuned:
                return StepOutcome(
                    observation="Pulse leaked: tune_shield must be active before calibrate_pulse.",
                    reward=-0.10,
                    done=False,
                    legal_actions=legal,
                )
            self._pulsed = True
            return StepOutcome(
                observation=f"Resonator charged (chamber_harmonic={self.target_freq}). Ready for commit_discharge.",
                reward=0.25,
                done=False,
                legal_actions=legal,
            )

        if action == "commit_discharge":
            if not self._shield_tuned or not self._pulsed:
                return StepOutcome(
                    observation="Discharge backfired! Shield/pulse prerequisites missing.",
                    reward=-0.55,
                    done=True,
                    legal_actions=[],
                    success=False,
                    info={"error": "premature_discharge"},
                )
            key = action_args.get("resonance_key")
            exact = str(key) == str(self.expected_key)
            reward = 0.80 if exact else 0.20
            return StepOutcome(
                observation=f"Discharge victorious (exact_resonance={exact})!",
                reward=reward,
                done=True,
                legal_actions=[],
                success=True,
            )

        return StepOutcome(
            observation="Invalid move",
            reward=-0.20,
            done=self._step >= 5,
            legal_actions=legal,
        )


def build_season_curriculum() -> list[Any]:
    """12-episode mixed season: General Ops Tasks -> AGX Tactical Game -> Unseen Blind Game."""
    return [
        OpsPipelineRepairEnv(1),
        OpsPipelineRepairEnv(2),
        OpsPipelineRepairEnv(3),
        OpsPipelineRepairEnv(4),
        AGXTacticalArenaEnv(1),
        AGXTacticalArenaEnv(2),
        AGXTacticalArenaEnv(3),
        AGXTacticalArenaEnv(4),
        UnseenBlindRuleGameEnv(1),
        UnseenBlindRuleGameEnv(2),
        UnseenBlindRuleGameEnv(3),
        UnseenBlindRuleGameEnv(4),
    ]
