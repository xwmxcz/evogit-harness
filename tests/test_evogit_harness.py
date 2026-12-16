"""Comprehensive unit and end-to-end integration tests for unattended EvoGit-Harness."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from benchmarks.runner import run_ablation_suite
from benchmarks.simulated_models import SimulatedScaleLLM
from evogit_harness.adapters.agx_gym import AGXGymSession
from evogit_harness.evolution.harness import EvoGitHarness
from evogit_harness.evolution.meta_components import MetaModuleRuntime
from evogit_harness.evolution.version_tree import EvolutionGitTree
from evogit_harness.llm.client import LLMResponse, extract_json_object
from evogit_harness.llm.scale_adapter import ScaleAwareAdapter
from evogit_harness.memory.context_compiler import ContextBudgetCompiler
from evogit_harness.memory.store import HierarchicalMemoryStore
from evogit_harness.server.service import UnattendedHarnessService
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
from evogit_harness.workspace.tools import WorkspacePermissions, WorkspaceToolset


class _DummyGymEnv:
    def reset(self, **kwargs):
        return {"hp": 100, "tile": "bush"}, {"action_mask": [1, 0, 1]}

    def step(self, action):
        assert action in (0, 2)
        return {"hp": 100, "won": True}, 1.0, True, False, {"action_mask": [0, 1, 0], "success": True}


class _UnattendedDispatchTestBackend:
    """Deterministic backend verifying unattended task + AGX game shared memory."""

    model_name = "test-unattended-backend"

    def complete(self, messages, *, temperature=0.2, max_tokens=1024, json_mode=False) -> LLMResponse:
        sys_text = messages[0]["content"] if messages else ""
        usr_text = messages[-1]["content"] if len(messages) > 1 else ""
        if "Sort [9, 2, 7, 2, 5]" in usr_text:
            return LLMResponse(content='{"items": [2, 5, 7, 9], "count": 4}', model_name=self.model_name)
        if "Start x=3. Step A: x = x * 4 - 2" in usr_text:
            return LLMResponse(content='{"final_x": 8, "invariant_holds": false}', model_name=self.model_name)
        if "Causal Reflector" in sys_text:
            return LLMResponse(
                content=(
                    '{"causal_diagnosis": "Verified code execution before final submission.", '
                    '"world_rules": ["Verify generated scripts with run_python."], '
                    '"meta_playbooks": ["Probe low-cost actions before terminal commits."], '
                    '"candidate_skill": null, "config_overrides": {}, "meta_code_patches": {}}'
                ),
                model_name=self.model_name,
            )
        if "DISPATCHED TASK" in usr_text and "Tool `write_file` OK" not in usr_text:
            return LLMResponse(
                content='{"thought": "Write solution", "skill": null, "action": "write_file", "action_args": {"rel_path": "out.txt", "content": "42"}}',
                model_name=self.model_name,
            )
        if "DISPATCHED TASK" in usr_text or "Tool `write_file` OK" in usr_text:
            return LLMResponse(
                content='{"thought": "Submit verified output", "skill": null, "action": "finish_task", "action_args": {"summary": "Generated out.txt=42"}}',
                model_name=self.model_name,
            )
        return LLMResponse(
            content='{"thought": "Game move", "skill": null, "action": "act_0", "action_args": {}}',
            model_name=self.model_name,
        )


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

    def test_code_level_meta_component_rewrite_diff_and_rollback(self) -> None:
        meta_rt = MetaModuleRuntime()
        # Broken contract return type is rejected by sandbox gate
        ok_bad, msg_bad, _ = meta_rt.verify_and_stage(
            {"memory_scorer": "def score_memory(lexical, utility, recency, kind, is_unseen_domain):\n    return 'not_a_float'\n"}
        )
        self.assertFalse(ok_bad)
        self.assertIn("failed sandbox contract", msg_bad)

        # Valid code-level rewrite of `memory_scorer` passes contract and generates unified git diff
        upgraded_scorer = (
            "def score_memory(lexical: float, utility: float, recency: float, kind: str, is_unseen_domain: bool) -> float:\n"
            "    return 0.40 * lexical + 0.45 * utility + 0.15 * recency + (0.25 if is_unseen_domain else 0.0)\n"
        )
        ok_good, _, staged = meta_rt.verify_and_stage({"memory_scorer": upgraded_scorer})
        self.assertTrue(ok_good)

        base_cfg = HarnessPolicyConfig()
        tree = EvolutionGitTree(initial_config=base_cfg, canary_window=1, degradation_margin=0.15)
        root_id = tree.head_id
        tree.record_outcome_and_check_canary(reward=1.1, malformed_outputs=0)

        committed, _, node = tree.commit(
            base_cfg,
            [],
            episode_index=2,
            message="evolve: rewrite memory_scorer",
            new_meta_code=staged,
        )
        self.assertTrue(committed)
        self.assertIn("memory_scorer", node.modified_components)
        self.assertIn("--- a/meta/memory_scorer.py", node.code_diff)
        meta_rt.activate_snapshot(tree.current_meta_code())

        # Objective Canary degradation reverts the rewritten Python meta-module back to baseline!
        rb, failed, _ = tree.record_outcome_and_check_canary(reward=-0.4, malformed_outputs=0)
        self.assertTrue(rb)
        self.assertEqual(failed.commit_id, node.commit_id)
        self.assertEqual(tree.head_id, root_id)
        meta_rt.activate_snapshot(tree.current_meta_code())
        self.assertNotIn("0.45 * utility", meta_rt.snapshot["memory_scorer"])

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
        self.assertEqual(legal, ["left", "cover"])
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
                self.assertEqual(evogit.rollbacks_triggered, 0)
            else:
                # Protected by either Pre-Commit Offline Replay Gate OR Online Canary Auto-Rollback!
                self.assertGreaterEqual(evogit.replay_blocks + evogit.rollbacks_triggered, 1)

    def test_unattended_modelscope_dispatch_shared_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = UnattendedHarnessService(
                backend=_UnattendedDispatchTestBackend(),
                state_dir=Path(tmp) / "season_state",
            )
            task_res = svc.dispatch_general_task(
                {
                    "task_id": "code_01",
                    "category": "code_eng",
                    "instruction": "Create out.txt containing 42.",
                    "max_steps": 4,
                }
            )
            self.assertTrue(task_res["success"])
            self.assertEqual(task_res["produced_files"].get("out.txt"), "42")

            game_res = svc.dispatch_game_steps(
                {
                    "game_id": "agx_tank_01",
                    "rules": "4-tank arena match",
                    "legal_actions": ["act_0", "act_1"],
                    "observations": ["Turn 1", "Turn 2"],
                    "step_rewards": [0.3, 0.5],
                }
            )
            self.assertEqual(len(game_res["actions_chosen"]), 2)

            audit = svc.export_audit_bundle()
            self.assertEqual(audit["health"]["episodes_completed"], 2)
            self.assertGreaterEqual(len(audit["memories"]), 2)

    def test_ui_live_season_payload_contains_meta_code_diffs(self) -> None:
        from evogit_harness.ui.server import build_live_season_payload

        payload = build_live_season_payload(scale="large", inject_fault=True, enable_rollback=True)
        self.assertEqual(payload["detected_tier"], "large")
        self.assertEqual(len(payload["episodes"]), 12)
        self.assertTrue(any("meta/" in c.get("code_diff", "") for c in payload["commits"]))

    def test_cross_domain_semantic_vector_zero_lexical_overlap(self) -> None:
        store = HierarchicalMemoryStore()
        target = store.add(
            MemoryKind.META_PLAYBOOK,
            "服务端接口报 429 限流超时后应采用指数退避等待重试",
            domain_tag="*",
            episode_index=1,
        )
        noise = store.add(
            MemoryKind.META_PLAYBOOK,
            "输出结构必须符合严格 JSON 字段规范",
            domain_tag="*",
            episode_index=1,
        )
        hits = store.retrieve(
            "盲测游戏主炮进入冷却期无法连续开火怎么安排节奏",
            domain_tag="unseen_game",
            current_episode=5,
            limit=2,
        )
        self.assertEqual(hits[0].memory_id, target.memory_id)
        self.assertNotEqual(hits[0].memory_id, noise.memory_id)

    def test_darwinian_multi_branch_ucb_selection_and_pruning(self) -> None:
        base_cfg = HarnessPolicyConfig()
        tree = EvolutionGitTree(
            initial_config=base_cfg,
            canary_window=1,
            degradation_margin=0.15,
            max_active_branches=3,
        )
        root_id = tree.head_id
        tree.record_outcome_and_check_canary(reward=0.90, malformed_outputs=0, domain="ops", episode_success=True)

        # Fork structural challenger branch B1
        cfg_b1 = base_cfg.clone()
        cfg_b1.exploration_rate = 0.10
        ok1, _, b1 = tree.commit(cfg_b1, [], episode_index=2, message="branch1: conservative exploration")
        self.assertTrue(ok1)
        # Both root trunk and challenger B1 stay ACTIVE in Darwinian population!
        self.assertEqual(len(tree.active_branches), 2)

        # UCB prioritizes untried challenger B1 immediately
        chosen = tree.select_branch_ucb()
        self.assertEqual(chosen.commit_id, b1.commit_id)
        tree.record_outcome_and_check_canary(reward=1.25, malformed_outputs=0, domain="ops", episode_success=True)

        # Fork terrible branch B2 -> gets pruned by Canary while B1 & root survive!
        cfg_b2 = base_cfg.clone()
        cfg_b2.exploration_rate = 0.55
        ok2, _, b2 = tree.commit(cfg_b2, [], episode_index=3, message="branch2: reckless exploration")
        self.assertTrue(ok2)
        self.assertEqual(len(tree.active_branches), 3)
        rb, failed, _ = tree.record_outcome_and_check_canary(
            reward=-0.50, malformed_outputs=0, domain="ops", episode_success=False
        )
        self.assertTrue(rb)
        self.assertEqual(failed.commit_id, b2.commit_id)
        # Best surviving branch B1 (1.25 > 0.90) becomes active HEAD!
        self.assertEqual(tree.head_id, b1.commit_id)
        self.assertIn(root_id, [b.commit_id for b in tree.active_branches])

    def test_intrinsic_critic_unlabeled_closed_season_rollback(self) -> None:
        from benchmarks.environments import OpsPipelineRepairEnv

        # Disable pre-commit replay gate so toxic patch reaches online execution in 100% UNLABELED reward mode
        harness = EvoGitHarness(
            backend=SimulatedScaleLLM("large", inject_fault_on_reflection=2),
            canary_window=1,
            enable_replay_gate=False,
        )
        for seed in (1, 2, 3, 4):
            harness.run_episode(
                OpsPipelineRepairEnv(seed),
                max_steps=6,
                enable_rsi=True,
                enable_rollback=True,
                unlabeled_reward=True,  # Zero external ground-truth rewards exposed!
            )
        rolled = [c for c in harness.version_tree.commits if c.status == "ROLLED_BACK"]
        self.assertGreaterEqual(len(rolled), 1)

    def test_studio_proxy_querystring_and_subpath_routing(self) -> None:
        import threading
        import urllib.request
        from evogit_harness.server.service import create_unattended_http_server

        with tempfile.TemporaryDirectory() as tmp:
            svc = UnattendedHarnessService(
                backend=_UnattendedDispatchTestBackend(),
                state_dir=Path(tmp) / "srv_state",
            )
            httpd = create_unattended_http_server(svc, host="127.0.0.1", port=0)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                for path in (
                    "/?__theme=light&__sign=xyz",
                    "/api/v1/studio/ChenWen0917/evogit-harness/gradio/?__theme=light",
                    "/api/v1/studio/ChenWen0917/evogit-harness/gradio/api/state",
                    "/api/v1/studio/ChenWen0917/evogit-harness/gradio/health",
                ):
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}{path}",
                        headers={"Accept": "text/html,application/json"},
                    )
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        self.assertEqual(resp.status, 200)
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_web_fetch_markdown_extraction_and_ssrf_guard(self) -> None:
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from evogit_harness.workspace.research_tools import fetch_web_document, is_safe_public_url

        # 1. SSRF Guard blocks loopback, cloud metadata IP, and file:// scheme by default
        ok_meta, msg_meta = is_safe_public_url("http://169.254.169.254/latest/meta-data/")
        self.assertFalse(ok_meta)
        self.assertIn("SSRF", msg_meta)
        ok_file, _ = is_safe_public_url("file:///etc/passwd")
        self.assertFalse(ok_file)

        # 2. Local HTML distillation test (with explicit test flag allow_private_network=True)
        sample_html = (
            "<html><head><title>RSI Spec</title><script>alert(1)</script></head>"
            "<body><h2>Core Findings</h2><p>Accuracy reached 99.1%.</p>"
            '<a href="/cite1">Citation One</a></body></html>'
        )

        class _DocHandler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                body = sample_html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt, *args):
                return

        srv = HTTPServer(("127.0.0.1", 0), _DocHandler)
        p = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            ok, md, meta = fetch_web_document(f"http://127.0.0.1:{p}/doc", allow_private_network=True)
            self.assertTrue(ok)
            self.assertIn("# RSI Spec", md)
            self.assertIn("## Core Findings", md)
            self.assertIn("Accuracy reached 99.1%.", md)
            self.assertNotIn("alert(1)", md)
            self.assertEqual(meta["links_count"], 1)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_tabular_dataset_profiler_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_file = root / "metrics.csv"
            csv_file.write_text("run_id,latency_ms,status\n1,12.5,ok\n2,18.0,ok\n3,,fail\n", encoding="utf-8")
            tools = WorkspaceToolset(root)
            res = tools.execute("inspect_dataset", {"rel_path": "metrics.csv", "sample_rows": 2})
            self.assertTrue(res.ok)
            self.assertIn("Rows Profiled: 3", res.output)
            self.assertIn("latency_ms [numeric]: non_null=2/3", res.output)
            self.assertIn("status [categorical/text]", res.output)

    def test_long_horizon_checkpoint_pause_resume_and_scratchpad(self) -> None:
        from benchmarks.environments import OpsPipelineRepairEnv

        with tempfile.TemporaryDirectory() as tmp:
            harness = EvoGitHarness(
                backend=SimulatedScaleLLM("large"),
                state_dir=Path(tmp) / "ckpt_state",
            )
            env1 = OpsPipelineRepairEnv(7)
            # Run only first 2 steps, then simulate mid-task interruption!
            partial = harness.run_episode(
                env1,
                max_steps=6,
                checkpoint_key="ops_long_07",
                interrupt_after_steps=2,
            )
            self.assertEqual(len(partial.steps), 2)
            self.assertFalse(partial.success)

            loaded = harness.checkpoints.load("ops_long_07")
            self.assertIsNotNone(loaded)
            self.assertFalse(loaded.completed)
            self.assertEqual(loaded.next_step_index, 2)
            loaded.update_milestone("m1", "Inspect logs & dry-run", "done")
            loaded.record_finding("target_formula", "(expected*31 + observed*17) % 997")
            harness.checkpoints.save("ops_long_07", loaded)

            # Fresh env instance automatically fast-forwards deterministic steps & resumes at step 2 -> completion!
            env2 = OpsPipelineRepairEnv(7)
            resumed = harness.run_episode(
                env2,
                max_steps=6,
                checkpoint_key="ops_long_07",
                resume_from_checkpoint=True,
            )
            self.assertGreater(len(resumed.steps), 2)
            self.assertEqual([s.step_index for s in resumed.steps[:3]], [0, 1, 2])
            self.assertTrue(resumed.success)
            self.assertTrue(harness.checkpoints.load("ops_long_07").completed)

    def test_workspace_toolset_safety_and_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = WorkspaceToolset(root, WorkspacePermissions(allow_write=True, allow_shell=False))

            esc = tools.execute("read_file", {"rel_path": "../outside.txt"})
            self.assertFalse(esc.ok)
            self.assertIn("escapes workspace", esc.output)

            w_res = tools.execute("write_file", {"rel_path": "pkg/hello.py", "content": "def greet():\n    return 'hi'\n"})
            self.assertTrue(w_res.ok)
            self.assertIn("+def greet():", w_res.diff)

    def test_agx_preflight_validator_js_and_python_constraints(self) -> None:
        from evogit_harness.agx.validator import AGXLocalPreFlightValidator

        val = AGXLocalPreFlightValidator()

        # 1. JS Tank valid vs illegal extra key
        ok_tank = val.validate("tank", "function act(obs) { return { commands: ['move_n', 'fire'] }; }")
        self.assertTrue(ok_tank.ok, ok_tank.errors)
        bad_tank = val.validate("tank", "function act(obs) { return { commands: [], cheat: 1 }; }")
        self.assertFalse(bad_tank.ok)
        self.assertTrue(any("disallowed keys" in e for e in bad_tank.errors))

        # 2. JS Poker duplicate sparring: Tight-Aggressive bot beats always-fold baseline
        tag_poker = """
        function act(view) {
          const c0 = view.me.cards[0][0], c1 = view.me.cards[1][0];
          const ranks = '23456789TJQKA';
          const hi = Math.max(ranks.indexOf(c0), ranks.indexOf(c1));
          const pair = c0 === c1;
          if ((pair || hi >= 10) && view.canRaise) return { type: view.legal.includes('bet') ? 'bet' : 'raise', to: view.minRaiseTo };
          if (view.toCall === 0) return { type: 'check' };
          return hi >= 8 ? { type: 'call' } : { type: 'fold' };
        }
        """
        fold_poker = "function act(view) { return { type: view.toCall > 0 ? 'fold' : 'check' }; }"
        self.assertTrue(val.validate("poker", tag_poker).ok)
        spar = val.spar_poker_duplicate(tag_poker, fold_poker, duplicate_deals=16)
        self.assertTrue(spar["ok"], spar)
        self.assertGreater(spar["net_chips"], 0)

        # 3. Python Kitchen 2,736-byte cap & `act` requires `target`
        ok_kit = val.validate("kitchen", "def act(obs):\n    return {'move': [1, 0], 'act': 'interact', 'target': [2, 1]}\n")
        self.assertTrue(ok_kit.ok, ok_kit.errors)
        no_tgt = val.validate("kitchen", "def act(obs):\n    return {'act': 'interact'}\n")
        self.assertFalse(no_tgt.ok)
        big_kit = val.validate("kitchen", "def act(obs):\n    return {'move': [1] * 1500}\n")
        self.assertFalse(big_kit.ok)
        self.assertTrue(any("2736B" in e for e in big_kit.errors))

        # 4. Python Racing requires `design.json` + banned network import check
        no_design = val.validate("racing", "def act(obs):\n    return {'throttle': 0.9, 'brake': 0.0, 'steer': 0.0}\n")
        self.assertFalse(no_design.ok)
        ok_race = val.validate(
            "racing",
            "def act(obs):\n    return {'throttle': 0.9, 'brake': 0.0, 'steer': 0.0}\n",
            extra_files={"design.json": '{"design": {"wing_angle": 0.4}}'},
        )
        self.assertTrue(ok_race.ok, ok_race.errors)

        banned = val.validate("mcai", "import urllib.request\ndef act(obs):\n    return {}\n")
        self.assertFalse(banned.ok)
        self.assertTrue(any("Banned AGX Python import" in e for e in banned.errors))

    def test_agx_ndjson_telemetry_and_bundle_packaging(self) -> None:
        import io
        import zipfile
        from evogit_harness.agx.client import AGXArenaClient

        ndjson = "\n".join(
            [
                '{"type": "metadata", "game_id": "mcai", "seat": 2}',
                '{"type": "decision", "action": {"macro": "collect"}, "applied_action": {"macro": "collect"}, "fault": null}',
                '{"type": "decision", "action": {"bad": 1}, "applied_action": {}, "fault": "TIMEOUT_20MS"}',
                '{"type": "outcome", "rank": 1, "score": 88.5}',
            ]
        )
        digest = AGXArenaClient.parse_training_ndjson(ndjson, job_id="job_42")
        self.assertEqual(digest.game_id, "mcai")
        self.assertEqual(digest.seat, 2)
        self.assertEqual(digest.total_decisions, 2)
        self.assertEqual(digest.fault_count, 1)
        self.assertEqual(digest.fault_samples, ["TIMEOUT_20MS"])
        self.assertEqual(digest.rank, 1)
        self.assertEqual(digest.score, 88.5)

        raw_zip = AGXArenaClient.build_python_bundle_zip(
            "def act(obs):\n    return {'throttle': 1.0, 'brake': 0.0, 'steer': 0.0}\n",
            extra_files={"design.json": '{"design": {}}'},
        )
        with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
            self.assertEqual(sorted(zf.namelist()), ["agent.py", "design.json"])

    def test_agx_bot_evolution_runner_with_auto_repair_and_shared_memory(self) -> None:
        import json
        from evogit_harness.agx.client import AGXGameProfile
        from evogit_harness.agx.evolver import AGXBotEvolutionRunner
        from evogit_harness.llm.client import LLMResponse

        class _MockAGXSynthesizerLLM:
            model_name = "mock-agx-evolver"

            def __init__(self) -> None:
                self.calls = 0

            def complete(self, messages, *, temperature=0.2, max_tokens=1024, json_mode=False):
                usr = messages[-1]["content"] if messages else ""
                if "Sort [9, 2, 7, 2, 5]" in usr:
                    return LLMResponse(content='{"items": [2, 5, 7, 9], "count": 4}', model_name=self.model_name)
                if "Start x=3. Step A: x = x * 4 - 2" in usr:
                    return LLMResponse(content='{"final_x": 8, "invariant_holds": true}', model_name=self.model_name)
                self.calls += 1
                # First synthesis intentionally emits an extra illegal key to trigger Pre-Flight Self-Repair!
                if "Pre-Flight Errors" not in usr:
                    return LLMResponse(
                        content=json.dumps(
                            {
                                "rationale": "Initial draft with accidental extra key",
                                "world_rule": "BedWars act() CPU budget is strictly <=20ms.",
                                "meta_playbook": "Pre-validate schema contracts locally before consuming quota.",
                                "code": "import socket\ndef act(obs):\n    return {'macro': 'collect'}\n",
                            }
                        ),
                        model_name=self.model_name,
                    )
                return LLMResponse(
                    content=json.dumps(
                        {
                            "rationale": "Removed banned socket import and used fast macro heuristic.",
                            "code": "def act(obs):\n    return {'task': {'kind': 'collect'}}\n",
                        }
                    ),
                    model_name=self.model_name,
                )

        with tempfile.TemporaryDirectory() as tmp:
            harness = EvoGitHarness(backend=_MockAGXSynthesizerLLM(), state_dir=Path(tmp) / "state")
            runner = AGXBotEvolutionRunner(harness=harness)
            profile = AGXGameProfile(
                game_id="mcai",
                title="起床战争",
                language="python",
                rules_version="rsi-mcai-1.0",
                participant_count=4,
                rules_markdown="# BedWars\nReturn macro or control dict within 20ms.",
                example_code="def act(obs):\n    return {}\n",
                competition_id="11466c0a-1bc8-5033-b8d1-93b67b4dd02a",
            )
            res = runner.evolve_game("mcai", rounds=1, profile_override=profile)
            self.assertTrue(res.preflight_ok)
            self.assertEqual(res.promoted_generation, 1)
            self.assertTrue(Path(res.saved_bot_path).exists())
            self.assertTrue(Path(res.saved_bundle_zip).exists())
            self.assertGreaterEqual(len(harness.memory), 2)


if __name__ == "__main__":
    unittest.main()
