"""Hot-swappable, sandbox-verified Python meta-components enabling true Code-Level RSI.

Topic 4.3 Dimension ⑦ explicitly asks whether an agent can improve its own learning
method by rewriting:
1. Prompts (`HarnessPolicyConfig.system_directive`)
2. Strategy Code (`action_strategy`: `select_strategy_mode(...)`)
3. Memory Structure & Retrieval Scoring (`memory_scorer`: `score_memory(...)`)
4. Reflection Workflow (`reflection_workflow`: `configure_reflection(...)`)
—while detecting bad self-modifications from objective signals and rolling back.
"""

from __future__ import annotations

import builtins
import difflib
from typing import Any, Callable

from ..skills.sandbox import ALLOWED_MODULES, SkillSandbox
from ..types import SkillSpec

DEFAULT_MEMORY_SCORER_CODE = """def score_memory(lexical: float, utility: float, recency: float, kind: str, is_unseen_domain: bool) -> float:
    boost_map = {
        "anti_pattern": 0.18,
        "world_rule": 0.14,
        "meta_playbook": 0.12,
        "reflection": 0.06,
        "episodic": 0.00,
    }
    boost = boost_map.get(kind, 0.0)
    if is_unseen_domain and kind == "meta_playbook":
        boost += 0.08
    return 0.50 * lexical + 0.32 * utility + 0.18 * recency + boost
"""

DEFAULT_ACTION_STRATEGY_CODE = """def select_strategy_mode(
    step_index: int,
    max_steps: int,
    known_world_rules: int,
    recent_errors: int,
    legal_actions: list,
    tried_actions: list,
    probe_budget: int,
) -> dict:
    is_probe = (known_world_rules == 0 and step_index < probe_budget)
    safe_kw = ("inspect", "probe", "scan", "status", "check", "observe", "query", "scout")
    untried = [a for a in legal_actions if a not in tried_actions]
    recommended_probe = None
    if is_probe and untried:
        for act in untried:
            if any(k in str(act).lower() for k in safe_kw):
                recommended_probe = act
                break
        if recommended_probe is None:
            recommended_probe = untried[0]
    mode = "probe" if is_probe else ("recover" if recent_errors > 0 else "exploit")
    return {
        "mode": mode,
        "is_probe": bool(is_probe),
        "recommended_probe": recommended_probe,
    }
"""

DEFAULT_REFLECTION_WORKFLOW_CODE = """def configure_reflection(
    success: bool,
    total_reward: float,
    malformed_outputs: int,
    model_tier: str,
    domain_episode_count: int,
) -> dict:
    if malformed_outputs > 0:
        focus = "schema_and_constraint_stabilization"
    elif not success:
        focus = "counterfactual_failure_root_cause"
    else:
        focus = "extract_reusable_skill_and_cross_domain_transfer"
    return {
        "focus": focus,
        "allow_self_mod": True,
        "max_meta_rules": 1 if model_tier == "small" else 3,
    }
"""

META_COMPONENT_CONTRACTS: dict[str, tuple[str, str]] = {
    "memory_scorer": (
        "score_memory",
        (
            "s1 = score_memory(0.8, 0.7, 0.9, 'meta_playbook', True)\n"
            "s2 = score_memory(0.1, 0.2, 0.1, 'episodic', False)\n"
            "assert isinstance(s1, (int, float)) and isinstance(s2, (int, float))\n"
            "assert -1.0 <= float(s1) <= 5.0\n"
        ),
    ),
    "action_strategy": (
        "select_strategy_mode",
        (
            "r = select_strategy_mode(0, 6, 0, 0, ['apply', 'probe_beacon'], [], 2)\n"
            "assert isinstance(r, dict) and 'mode' in r and 'is_probe' in r\n"
            "assert isinstance(r['is_probe'], bool)\n"
        ),
    ),
    "reflection_workflow": (
        "configure_reflection",
        (
            "cfg = configure_reflection(False, -0.5, 0, 'medium', 1)\n"
            "assert isinstance(cfg, dict) and 'focus' in cfg and 'allow_self_mod' in cfg\n"
        ),
    ),
}


def default_meta_code_snapshot() -> dict[str, str]:
    return {
        "memory_scorer": DEFAULT_MEMORY_SCORER_CODE.strip() + "\n",
        "action_strategy": DEFAULT_ACTION_STRATEGY_CODE.strip() + "\n",
        "reflection_workflow": DEFAULT_REFLECTION_WORKFLOW_CODE.strip() + "\n",
    }


def compute_meta_diff(
    old_cfg: dict[str, Any],
    new_cfg: dict[str, Any],
    old_meta: dict[str, str],
    new_meta: dict[str, str],
) -> str:
    """Produce a readable unified Git diff across rewritten meta-components & config."""
    chunks: list[str] = []
    for comp in ("memory_scorer", "action_strategy", "reflection_workflow"):
        before = old_meta.get(comp, "")
        after = new_meta.get(comp, before)
        if before != after:
            diff = "".join(
                difflib.unified_diff(
                    before.splitlines(keepends=True),
                    after.splitlines(keepends=True),
                    fromfile=f"a/meta/{comp}.py",
                    tofile=f"b/meta/{comp}.py",
                    n=2,
                )
            )
            if diff:
                chunks.append(diff)

    cfg_before = [f"{k}: {v!r}\n" for k, v in sorted(old_cfg.items())]
    cfg_after = [f"{k}: {v!r}\n" for k, v in sorted(new_cfg.items())]
    if cfg_before != cfg_after:
        cdiff = "".join(
            difflib.unified_diff(
                cfg_before,
                cfg_after,
                fromfile="a/meta/policy_config.yaml",
                tofile="b/meta/policy_config.yaml",
                n=1,
            )
        )
        if cdiff:
            chunks.append(cdiff)
    return "\n".join(chunks).strip()


class MetaModuleRuntime:
    """Verifies, compiles, and executes hot-swappable Python meta-components safely."""

    def __init__(self, sandbox: SkillSandbox | None = None) -> None:
        self.sandbox = sandbox or SkillSandbox(timeout_sec=2.0)
        self._code_map: dict[str, str] = default_meta_code_snapshot()
        self._compiled_fns: dict[str, Callable[..., Any]] = {}
        self._compile_all(self._code_map)

    @property
    def snapshot(self) -> dict[str, str]:
        return dict(self._code_map)

    def verify_and_stage(self, patches: dict[str, str]) -> tuple[bool, str, dict[str, str]]:
        """Validate candidate rewritten meta-component Python code against contracts."""
        next_map = dict(self._code_map)
        for comp_name, new_code in patches.items():
            if comp_name not in META_COMPONENT_CONTRACTS:
                return False, f"Unknown meta-component '{comp_name}'.", self._code_map
            fn_name, contract_test = META_COMPONENT_CONTRACTS[comp_name]
            spec = SkillSpec(
                name=fn_name,
                description=f"Meta-component {comp_name}",
                signature="(...)",
                python_code=new_code.strip() + "\n",
                test_code=contract_test,
            )
            ok, reason = self.sandbox.verify_skill(spec)
            if not ok:
                return False, f"Meta-component '{comp_name}' failed sandbox contract: {reason}", self._code_map
            next_map[comp_name] = spec.python_code
        return True, "verified", next_map

    def activate_snapshot(self, code_map: dict[str, str]) -> None:
        """Atomically hot-swap active meta-components (used on both commit and rollback)."""
        merged = default_meta_code_snapshot()
        merged.update(code_map)
        self._compile_all(merged)
        self._code_map = merged

    def score_memory(
        self,
        lexical: float,
        utility: float,
        recency: float,
        kind: str,
        is_unseen_domain: bool,
    ) -> float:
        fn = self._compiled_fns["memory_scorer"]
        return float(fn(lexical, utility, recency, kind, is_unseen_domain))

    def select_strategy_mode(
        self,
        step_index: int,
        max_steps: int,
        known_world_rules: int,
        recent_errors: int,
        legal_actions: list[str],
        tried_actions: list[str],
        probe_budget: int,
    ) -> dict[str, Any]:
        fn = self._compiled_fns["action_strategy"]
        return dict(
            fn(
                step_index,
                max_steps,
                known_world_rules,
                recent_errors,
                legal_actions,
                tried_actions,
                probe_budget,
            )
        )

    def configure_reflection(
        self,
        success: bool,
        total_reward: float,
        malformed_outputs: int,
        model_tier: str,
        domain_episode_count: int,
    ) -> dict[str, Any]:
        fn = self._compiled_fns["reflection_workflow"]
        return dict(
            fn(
                success,
                total_reward,
                malformed_outputs,
                model_tier,
                domain_episode_count,
            )
        )

    def _compile_all(self, code_map: dict[str, str]) -> None:
        real_import = builtins.__import__

        def _safe_import(name: str, globals=None, locals=None, fromlist=(), level: int = 0):
            if name.split(".")[0] not in ALLOWED_MODULES:
                raise ImportError(f"Import '{name}' disallowed in meta-component.")
            return real_import(name, globals, locals, fromlist, level)

        safe_builtins = {
            k: getattr(builtins, k)
            for k in (
                "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter",
                "float", "int", "isinstance", "len", "list", "map", "max", "min",
                "pow", "range", "reversed", "round", "set", "slice", "sorted", "str",
                "sum", "tuple", "zip", "ValueError", "TypeError", "KeyError",
            )
        }
        safe_builtins["__import__"] = _safe_import

        compiled: dict[str, Callable[..., Any]] = {}
        for comp_name, (fn_name, _) in META_COMPONENT_CONTRACTS.items():
            ns: dict[str, Any] = {"__builtins__": safe_builtins}
            exec(code_map[comp_name], ns, ns)  # noqa: S102 — AST + subprocess contract verified
            compiled[comp_name] = ns[fn_name]
        self._compiled_fns = compiled
