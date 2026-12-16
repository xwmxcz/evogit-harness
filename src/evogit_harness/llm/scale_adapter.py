"""Scale-aware capability probe and policy calibration across Small/Medium/Large models.

Topic 4.3 explicitly evaluates every harness across three frozen open-source models
(Small, Medium, Large) without allowing model-name hardcoding. ScaleAwareAdapter
runs behavioral micro-probes at startup to calibrate context budgets, prompt
scaffolding, and skill-compilation preferences automatically.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..types import HarnessPolicyConfig, ModelTier
from .client import LLMBackend, extract_json_object


@dataclass
class CalibrationReport:
    """Behavioral probe measurements used to select a ModelTier."""

    tier: ModelTier
    schema_score: float
    reasoning_score: float
    avg_latency_ms: float


class ScaleAwareAdapter:
    """Behavioral capability calibrator that avoids model-name hardcoding."""

    def calibrate(self, backend: LLMBackend) -> tuple[CalibrationReport, HarnessPolicyConfig]:
        """Run domain-agnostic micro-probes to determine effective model capacity."""
        schema_score = 0.0
        reasoning_score = 0.0
        latencies: list[float] = []

        # Probe 1: Strict nested JSON schema & constraint adherence
        probe_1 = [
            {
                "role": "system",
                "content": "Return ONLY a JSON object with keys 'items' (sorted ascending ints) and 'count' (int).",
            },
            {
                "role": "user",
                "content": "Sort [9, 2, 7, 2, 5] ascending without duplicates and report count.",
            },
        ]
        try:
            resp1 = backend.complete(probe_1, temperature=0.0, max_tokens=128, json_mode=True)
            latencies.append(resp1.latency_ms)
            obj1 = extract_json_object(resp1.content)
            if isinstance(obj1.get("items"), list) and isinstance(obj1.get("count"), int):
                schema_score += 0.5
                if obj1["items"] == [2, 5, 7, 9] and obj1["count"] == 4:
                    schema_score += 0.5
        except Exception:
            schema_score = 0.0

        # Probe 2: Multi-step state tracking & counterfactual deduction (with brief trace field)
        probe_2 = [
            {
                "role": "system",
                "content": 'Return ONLY JSON: {"trace": "<brief calc>", "final_x": <int>, "invariant_holds": <bool>}.',
            },
            {
                "role": "user",
                "content": (
                    "Start x=3. Step A: x = x * 4 - 2. Step B: if x > 8 then x = x // 2 else x = x + 5. "
                    "Step C: x = x + 3. Set invariant_holds=true if final_x is prime else false."
                ),
            },
        ]
        try:
            resp2 = backend.complete(probe_2, temperature=0.0, max_tokens=160, json_mode=True)
            latencies.append(resp2.latency_ms)
            obj2 = extract_json_object(resp2.content)
            # x=3 -> A:10 -> B:5 -> C:8; 8 is not prime (False)
            if obj2.get("final_x") == 8:
                reasoning_score += 0.6
            if obj2.get("invariant_holds") is False:
                reasoning_score += 0.4
        except Exception:
            reasoning_score = 0.0

        composite = 0.45 * schema_score + 0.55 * reasoning_score
        avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

        if composite >= 0.85:
            tier = ModelTier.LARGE
        elif composite >= 0.50:
            tier = ModelTier.MEDIUM
        else:
            tier = ModelTier.SMALL

        report = CalibrationReport(
            tier=tier,
            schema_score=schema_score,
            reasoning_score=reasoning_score,
            avg_latency_ms=avg_latency,
        )
        return report, self.default_config_for_tier(tier)

    @staticmethod
    def default_config_for_tier(tier: ModelTier) -> HarnessPolicyConfig:
        """Return capacity-appropriate initial policy defaults."""
        if tier == ModelTier.SMALL:
            return HarnessPolicyConfig(
                system_directive=(
                    "Act concisely. Prefer invoking verified skills over manual calculation. "
                    "Follow anti-patterns strictly and output compact JSON."
                ),
                context_token_budget=1600,
                exploration_rate=0.15,
                cold_start_probe_steps=1,
                max_memory_items=4,
                prefer_compiled_skills=True,
                reflection_depth=1,
            )
        if tier == ModelTier.MEDIUM:
            return HarnessPolicyConfig(
                system_directive=(
                    "Observe environment rules systematically, reuse verified skills, "
                    "apply cross-domain playbooks, and output valid JSON decisions."
                ),
                context_token_budget=3200,
                exploration_rate=0.20,
                cold_start_probe_steps=1,
                max_memory_items=6,
                prefer_compiled_skills=True,
                reflection_depth=2,
            )
        return HarnessPolicyConfig(
            system_directive=(
                "Formulate explicit hypotheses in unfamiliar tasks, synthesize reusable "
                "Python skills to offload exact calculations, transfer abstract principles "
                "across domains, and output structured JSON decisions."
            ),
            context_token_budget=5600,
            exploration_rate=0.22,
            cold_start_probe_steps=1,
            max_memory_items=9,
            prefer_compiled_skills=True,
            reflection_depth=3,
        )
