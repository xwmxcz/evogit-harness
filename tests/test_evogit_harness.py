"""Comprehensive unit and end-to-end integration tests for EvoGit-Harness."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from benchmarks.runner import run_ablation_suite
from benchmarks.simulated_models import SimulatedScaleLLM
from evogit_harness.adapters.agx_gym import AGXGymSession
from evogit_harness.evolution.harness import EvoGitHarness
from evogit_harness.evolution.version_tree import EvolutionGitTree
from evogit_harness.llm.client import extract_json_object
from evogit_harness.llm.scale_adapter import ScaleAwareAdapter
from evogit_harness.memory.context_compiler import ContextBudgetCompiler
from evogit_harness.memory.store import HierarchicalMemoryStore
from evogit_harness.skills.library import SelfGrowingSkillLibrary
from evogit_harness.skills.sandbox import SkillSandbox
from evogit_harness.types import (
    ActionStep,
    EnvironmentSpec,
    HarnessPolicyConfig,
    MemoryKind,
    ModelTier,
    SkillSpec,
)


class _DummyGymEnv:
    def reset(self, **kwargs):
        return {"hp": 100, "tile": "bush"}, {"action_mask": [1, 0, 1]}

    def step(self, action):
        assert action in (0, 2)
        return {"hp": 100, "won": True}, 1.0, True, False, {"action_mask": [0, 1, 0], "success": True}


class EvoGitHarnessTests(unittest.TestCase):
    def test_resilient_json_extractor(self) -> None:
        messy = 'Thinking step by step...\n```json\n{"action": "scout_arena", "args": [1, 2,],}\n```\nDone.'
        parsed = extract_json_object(messy)
        self.assertEqual(parsed["action"], "scout_arena")
        self.assertEqual(parsed["args"], [1, 2])

    def test_scale_aware_calibration_tiers(self) -> None:
        adapter = ScaleAwareAdapter()
        r_small, cfg_s = adapter.calibrate(SimulatedScaleLLM("small"))
        r_med, cfg_m = adapter.calibrate(SimulatedScaleLLM("medium"))
        r_large, cfg_l = adapter.calibrate(SimulatedScaleLLM("large"))

        self.assertEqual(r_small.tier, ModelTier.SMALL)
        self.assertEqual(r_med.tier, ModelTier.MEDIUM)
        self.assertEqual(r_large.tier, ModelTier.LARGE)
        self.assertLess(cfg_s.context_token_budget, cfg_m.context_token_budget)
        self.assertLess(cfg_m.context_token_budget, cfg_l.context_token_budget)

    def test_memory_dedup_retrieval_and_pruning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = HierarchicalMemoryStore(storage_path=Path(tmp) / "mem.json", max_episodic=3)
            m1 = store.add(MemoryKind.META_PLAYBOOK, "未知新游戏先做低成本规则探测再提交动作", domain_tag="*", episode_index=1)
            m2 = store.add(MemoryKind.META_PLAYBOOK, "未知新游戏先做低成本规则探测再提交动作", domain_tag="*", episode_index=2)
            self.assertEqual(m1.memory_id, m2.memory_id)
            self.assertGreater(m2.utility_score, 0.55)

            for idx in range(6):
                store.add(
                    MemoryKind.EPISODIC,
                    f"Unique episodic record alpha_{idx} beta_{idx * 17}",
                    domain_tag="ops",
                    episode_index=idx,
                )
            self.assertLessEqual(store.count_by_kind(MemoryKind.EPISODIC), 3)

            hits = store.retrieve("盲测新游戏如何探测规则", domain_tag="blind_game", current_episode=7)
            self.assertTrue(any(h.kind == MemoryKind.META_PLAYBOOK for h in hits))

    def test_context_budget_compiler_respects_limit(self) -> None:
        store = HierarchicalMemoryStore()
        for i in range(15):
            store.add(
                MemoryKind.META_PLAYBOOK,
                f"Cross-domain guideline #{i}: always verify state invariants before mutating system state " * 3,
                domain_tag="*",
            )
        history = [
            ActionStep(step_index=i, observation="x" * 300, thought="t", action="inspect_logs", reward=0.1)
            for i in range(10)
        ]
        compiler = ContextBudgetCompiler()
        policy = HarnessPolicyConfig(context_token_budget=900, max_memory_items=8)
        spec = EnvironmentSpec(env_id="e1", domain="ops", description="repair service", available_actions=["a", "b"])
        compiled = compiler.compile(
            env_spec=spec,
            observation="Current status alert",
            legal_actions=["a", "b"],
            history=history,
            policy=policy,
            memory_store=store,
            skills=[],
            subgoal="diagnose",
            is_probe_step=False,
            current_episode=3,
        )
        self.assertLessEqual(compiled.estimated_tokens, 980)

    def test_skill_sandbox_blocks_unsafe_and_timeouts(self) -> None:
        sandbox = SkillSandbox(timeout_sec=0.8)

        unsafe_import = SkillSpec(
            name="hack",
            description="bad",
            signature="()",
            python_code="import os\ndef hack(): return os.getcwd()",
            test_code="assert True",
        )
        ok, reason = sandbox.verify_skill(unsafe_import)
        self.assertFalse(ok)
        self.assertIn("Disallowed import", reason)

        infinite_loop = SkillSpec(
            name="hang",
            description="loop",
            signature="()",
            python_code="def hang():\n    while True:\n        pass",
            test_code="hang()",
        )
        ok_loop, reason_loop = sandbox.verify_skill(infinite_loop)
        self.assertFalse(ok_loop)
        self.assertIn("TimeoutExpired", reason_loop)

        lib = SelfGrowingSkillLibrary(sandbox=sandbox)
        valid_skill = SkillSpec(
            name="mod_diff",
            description="Compute modulo 97 delta",
            signature="(a: int, b: int)",
            python_code="def mod_diff(a: int, b: int):\n    return (a - b) % 97",
            test_code="assert mod_diff(100, 3) == 0",
        )
        ok_reg, _ = lib.register(valid_skill)
        self.assertTrue(ok_reg)
        ok_exec, val, _ = lib.invoke("mod_diff", {"a": 200, "b": 100})
        self.assertTrue(ok_exec)
        self.assertEqual(val, 3)

    def test_evolution_git_tree_canary_rollback_and_blacklist(self) -> None:
        base_cfg = HarnessPolicyConfig()
        tree = EvolutionGitTree(initial_config=base_cfg, canary_window=2, degradation_margin=0.15)
        root_id = tree.head_id

        # Record strong baseline performance on root commit
        tree.record_outcome_and_check_canary(reward=1.0, malformed_outputs=0)
        tree.record_outcome_and_check_canary(reward=0.9, malformed_outputs=0)

        # Commit a bad self-modification
        bad_cfg = base_cfg.clone()
        bad_cfg.system_directive = "Bad experimental prompt causing regression."
        committed, _, bad_node = tree.commit(bad_cfg, [], episode_index=3, message="exp: risky directive")
        self.assertTrue(committed)
        self.assertEqual(tree.head_id, bad_node.commit_id)

        # Two degraded episodes trigger Canary rollback automatically
        rb1, _, _ = tree.record_outcome_and_check_canary(reward=0.2, malformed_outputs=0)
        self.assertFalse(rb1)
        rb2, failed, reason = tree.record_outcome_and_check_canary(reward=0.1, malformed_outputs=0)
        self.assertTrue(rb2)
        self.assertIsNotNone(failed)
        self.assertIn("Canary reward regression", reason)
        self.assertEqual(tree.head_id, root_id)

        # Attempting to re-commit the exact same bad configuration is blocked by blacklist
        re_ok, re_msg, _ = tree.commit(bad_cfg, [], episode_index=5, message="retry same bad config")
        self.assertFalse(re_ok)
        self.assertIn("anti-pattern", re_msg)

    def test_agx_gym_adapter_action_mask(self) -> None:
        spec = EnvironmentSpec(
            env_id="agx_demo",
            domain="agx_game",
            description="demo",
            available_actions=["left", "shoot", "cover"],
        )
        sess = AGXGymSession(_DummyGymEnv(), spec=spec)
        obs, legal = sess.reset()
        self.assertIn("bush", obs)
        self.assertEqual(legal, ["left", "cover"])  # mask [1, 0, 1] excludes "shoot"
        out = sess.step("cover", {})
        self.assertTrue(out.done)
        self.assertTrue(out.success)

    def test_full_ablation_evogit_beats_frozen_and_naive(self) -> None:
        harness = EvoGitHarness(backend=SimulatedScaleLLM("medium"))
        clean_ok, _ = harness.audit_clean_initial_state()
        self.assertTrue(clean_ok)

        summaries = run_ablation_suite(provider="simulated")
        by_key = {(s.scale, s.method): s for s in summaries}

        for scale in ("small", "medium", "large"):
            frozen = by_key[(scale, "Frozen Baseline")]
            naive = by_key[(scale, "Naive RSI (Unchecked)")]
            evogit = by_key[(scale, "EvoGit-Harness (Full)")]

            self.assertGreater(evogit.mean_reward, frozen.mean_reward + 0.5)
            self.assertGreater(evogit.mean_reward, naive.mean_reward + 0.3)
            self.assertGreaterEqual(evogit.blind_game_success_rate, 0.75)
            if scale == "small":
                # Scale-Aware Guardrail blocks risky prompt self-editing proactively on SMALL models
                self.assertEqual(evogit.rollbacks_triggered, 0)
            else:
                # Canary Auto-Rollback catches & reverts bad self-modifications on MEDIUM/LARGE models
                self.assertGreaterEqual(evogit.rollbacks_triggered, 1)

    def test_ui_live_season_payload(self) -> None:
        from evogit_harness.ui.server import build_live_season_payload

        payload = build_live_season_payload(scale="large", inject_fault=True, enable_rollback=True)
        self.assertEqual(payload["detected_tier"], "large")
        self.assertEqual(len(payload["episodes"]), 12)
        self.assertGreaterEqual(len(payload["commits"]), 3)
        self.assertGreaterEqual(len(payload["skills"]), 2)
        self.assertTrue(any(c["status"] == "ROLLED_BACK" for c in payload["commits"]))


if __name__ == "__main__":
    unittest.main()
