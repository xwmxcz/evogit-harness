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

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
