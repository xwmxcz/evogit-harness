"""Command-line entrypoint for EvoGit-Harness (`evogit` / `python -m evogit_harness.cli`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .evolution.harness import EvoGitHarness
from .evolution.version_tree import EvolutionGitTree
from .types import HarnessPolicyConfig


class _NoopProbeBackend:
    model_name = "audit-noop"

    def complete(self, messages, *, temperature=0.2, max_tokens=1024, json_mode=False):
        from .llm.client import LLMResponse

        return LLMResponse(content='{"items": [2, 5, 7, 9], "count": 4}', model_name=self.model_name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="evogit",
        description="EvoGit-Harness: Unattended Code-Level Recursive Self-Improving Agent Harness",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("audit", help="Verify Topic 4.3 fairness compliance (clean initial memory, skills, & meta-code)")

    bench_p = sub.add_parser("benchmark", help="Run multi-scale Long-Horizon RSI season ablation suite")
    bench_p.add_argument(
        "--provider",
        choices=["simulated", "openai"],
        default="simulated",
        help="Use 'simulated' for zero-key multi-scale validation or 'openai' for ModelScope/OpenAI APIs.",
    )
    bench_p.add_argument("--model", default=None, help="Model ID when --provider=openai (e.g. Qwen/Qwen2.5-7B-Instruct)")
    bench_p.add_argument(
        "--out",
        default="benchmarks/results/latest_benchmark.json",
        help="Output path for JSON benchmark metrics",
    )

    serve_p = sub.add_parser(
        "serve",
        help="Start unattended ModelScope Studio task/game dispatch server & read-only RSI Observatory",
    )
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    serve_p.add_argument("--port", type=int, default=7860, help="Bind port (default: 7860 for ModelScope Studio)")

    ui_p = sub.add_parser("ui", help="Open local Read-Only RSI Observatory in browser")
    ui_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ui_p.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    ui_p.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")

    log_p = sub.add_parser("log", help="Display Git-style self-modification commit, code-diff & rollback history")
    log_p.add_argument("--state-dir", required=True, help="Directory containing evolution_tree.json")

    agx_p = sub.add_parser(
        "agx",
        help="Pull live agx.cool specs, evolve & pre-flight validate JS/Python multiplayer bots, and optionally submit",
    )
    agx_p.add_argument(
        "--game",
        default="poker",
        help="AGX game_id ('tank','poker','fps','kitchen','rts','racing','mcai', 'all', or unseen blind game_id)",
    )
    agx_p.add_argument("--rounds", type=int, default=1, help="Evolution & pre-flight generations per game (default: 1)")
    agx_p.add_argument(
        "--preflight-only",
        action="store_true",
        help="Fetch live agx.cool specs & starter templates and run local pre-flight validation without LLM mutation",
    )
    agx_p.add_argument("--model", default=None, help="Frozen LLM model ID (default: Qwen/Qwen4-35B-A3B)")
    agx_p.add_argument("--api-base", default=None, help="OpenAI-compatible base URL")
    agx_p.add_argument("--api-key", default=None, help="LLM API key (falls back to EVOGIT_API_KEY / MODELSCOPE_API_TOKEN)")
    agx_p.add_argument("--state-dir", default=".evogit_state/agx_season", help="Shared persistent RSI state directory")
    agx_p.add_argument("--submit", action="store_true", help="Submit verified bot to agx.cool (requires AGX_API_KEY)")
    agx_p.add_argument("--out", default=None, help="Optional JSON file path to save evolution/pre-flight telemetry")

    args = parser.parse_args(argv)

    if args.cmd == "audit":
        harness = EvoGitHarness(backend=_NoopProbeBackend(), state_dir=None)
        ok, msg = harness.audit_clean_initial_state()
        print(f"[AUDIT] {'PASS' if ok else 'FAIL'}: {msg}")
        return 0 if ok else 1

    if args.cmd == "benchmark":
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from benchmarks.runner import format_markdown_table, run_ablation_suite

        out_path = Path(args.out)
        results = run_ablation_suite(provider=args.provider, model_name=args.model, output_json=out_path)
        print("\n=== EvoGit-Harness Long-Horizon RSI Ablation Results ===\n")
        print(format_markdown_table(results))
        evo_runs = [r for r in results if "EvoGit-Harness" in r.method]
        if evo_runs:
            sample = evo_runs[-1]
            print(f"\n=== Sample Evolution Git Log (scale={sample.scale}) ===\n")
            print(sample.git_log)
        print(f"\nSaved full metrics to: {out_path}")
        return 0

    if args.cmd == "serve":
        from .server.service import run_modelscope_server

        run_modelscope_server(host=args.host, port=args.port)
        return 0

    if args.cmd == "ui":
        from .ui.server import run_studio_server

        run_studio_server(host=args.host, port=args.port, open_browser=not args.no_browser)
        return 0

    if args.cmd == "log":
        tree_file = Path(args.state_dir) / "evolution_tree.json"
        if not tree_file.exists():
            print(f"No evolution_tree.json found under {args.state_dir}", file=sys.stderr)
            return 1
        tree = EvolutionGitTree(initial_config=HarnessPolicyConfig(), storage_path=tree_file)
        print(tree.format_log())
        return 0

    if args.cmd == "agx":
        import json

        from .agx.client import AGX_KNOWN_GAMES, AGXArenaClient
        from .agx.evolver import AGXBotEvolutionRunner
        from .agx.validator import AGXLocalPreFlightValidator
        from .llm.client import OpenAICompatibleClient

        client = AGXArenaClient()
        validator = AGXLocalPreFlightValidator()
        targets = list(AGX_KNOWN_GAMES.keys()) if args.game == "all" else [g.strip() for g in args.game.split(",") if g.strip()]

        if args.preflight_only:
            summary: list[dict[str, object]] = []
            all_ok = True
            print("=== AGX Arena Live Spec Fetch & Pre-Flight Validation ===")
            for gid in targets:
                prof = client.fetch_game_profile(gid)
                rep = validator.validate(
                    prof.game_id,
                    prof.example_code,
                    language=prof.language,
                    extra_files=prof.extra_template_files,
                )
                status = "PASS" if rep.ok else "FAIL"
                all_ok = all_ok and rep.ok
                print(
                    f"[{status}] {prof.game_id:8s} ({prof.language:10s}, rules={prof.rules_version}) | "
                    f"avg={rep.avg_act_ms:.2f}ms | bytes={rep.max_action_bytes}B | comp={prof.competition_id[:12]}..."
                )
                if not rep.ok:
                    print(f"       errors: {rep.errors}")
                summary.append(
                    {
                        "game_id": prof.game_id,
                        "title": prof.title,
                        "language": prof.language,
                        "rules_version": prof.rules_version,
                        "competition_id": prof.competition_id,
                        "preflight_ok": rep.ok,
                        "avg_act_ms": rep.avg_act_ms,
                        "max_action_bytes": rep.max_action_bytes,
                        "errors": rep.errors,
                    }
                )
            if args.out:
                out_p = Path(args.out)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            return 0 if all_ok else 1

        llm = OpenAICompatibleClient(model_name=args.model, api_base=args.api_base, api_key=args.api_key)
        harness = EvoGitHarness(backend=llm, state_dir=Path(args.state_dir))
        runner = AGXBotEvolutionRunner(harness=harness, client=client, validator=validator)
        results_payload: list[dict[str, object]] = []

        print(f"=== EvoGit-Harness x AGX Arena Autonomous Bot Evolution (model={llm.model_name}) ===")
        for gid in targets:
            res = runner.evolve_game(gid, rounds=max(1, args.rounds), submit_online=bool(args.submit))
            spar_txt = (
                f" | duplicate_sparring={res.sparring_net_chips:+.0f} chips ({res.sparring_bb_per_100:+.1f} BB/100)"
                if res.sparring_net_chips is not None and res.sparring_bb_per_100 is not None
                else ""
            )
            print(
                f"[{'OK' if res.preflight_ok else 'ERR'}] {res.game_id} ({res.language}, gen={res.promoted_generation}, "
                f"rollbacks={res.rollbacks}, avg={res.avg_act_ms:.2f}ms, max_bytes={res.max_action_bytes}B{spar_txt})\n"
                f"     bot={res.saved_bot_path}"
                + (f"\n     zip={res.saved_bundle_zip}" if res.saved_bundle_zip else "")
                + f"\n     rationale={res.rationale}"
            )
            results_payload.append(res.to_dict())

        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(results_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"\nSaved AGX evolution telemetry to: {out_p}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
