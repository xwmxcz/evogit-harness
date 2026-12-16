"""AST static security validator and timeout-isolated subprocess skill runner."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from typing import Any

from ..types import SkillSpec

ALLOWED_MODULES = frozenset(
    {
        "math",
        "statistics",
        "json",
        "re",
        "collections",
        "itertools",
        "functools",
        "heapq",
        "bisect",
    }
)

FORBIDDEN_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
    }
)


_WORKER_SCRIPT = r"""
import builtins
import json
import sys

ALLOWED_MODS = {
    "math", "statistics", "json", "re", "collections",
    "itertools", "functools", "heapq", "bisect",
}
_real_import = builtins.__import__

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in ALLOWED_MODS:
        raise ImportError(f"Import '{name}' is blocked by SkillSandbox.")
    return _real_import(name, globals, locals, fromlist, level)

SAFE_BUILTINS = {
    k: getattr(builtins, k)
    for k in (
        "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter",
        "float", "int", "isinstance", "len", "list", "map", "max", "min",
        "pow", "range", "reversed", "round", "set", "slice", "sorted", "str",
        "sum", "tuple", "zip", "Exception", "ValueError", "TypeError",
        "KeyError", "IndexError", "ZeroDivisionError", "AssertionError",
    )
}
SAFE_BUILTINS["__import__"] = _safe_import

payload = json.loads(sys.stdin.read())
mode = payload["mode"]
ns = {"__builtins__": SAFE_BUILTINS}

try:
    exec(payload["python_code"], ns, ns)
    if mode == "verify":
        exec(payload["test_code"], ns, ns)
        if payload["fn_name"] not in ns or not callable(ns[payload["fn_name"]]):
            raise AssertionError(f"Skill function '{payload['fn_name']}' not defined.")
        print(json.dumps({"ok": True, "result": "verified"}))
    elif mode == "execute":
        fn = ns[payload["fn_name"]]
        kwargs = payload.get("kwargs") or {}
        if isinstance(kwargs, dict):
            try:
                out = fn(**kwargs)
            except TypeError:
                out = fn(*kwargs.values())
        elif isinstance(kwargs, list):
            out = fn(*kwargs)
        else:
            out = fn(kwargs)
        print(json.dumps({"ok": True, "result": out}, default=str))
except Exception as exc:
    print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
"""


class SkillSandbox:
    """Validates and executes agent-synthesized Python skills in isolation."""

    def __init__(self, timeout_sec: float = 2.5) -> None:
        self.timeout_sec = timeout_sec

    def validate_ast(self, code: str) -> tuple[bool, str]:
        """Static AST check rejecting unsafe imports, dunder access, and builtins."""
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root not in ALLOWED_MODULES:
                        return False, f"Disallowed import: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                if node.level > 0 or mod not in ALLOWED_MODULES:
                    return False, f"Disallowed import-from: {node.module}"
            elif isinstance(node, ast.Name) and node.id.startswith("__"):
                return False, f"Disallowed dunder identifier: {node.id}"
            elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                return False, f"Disallowed dunder attribute: {node.attr}"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in FORBIDDEN_CALLS:
                    return False, f"Disallowed builtin call: {node.func.id}"

        return True, "ok"

    def verify_skill(self, skill: SkillSpec) -> tuple[bool, str]:
        """Verify AST safety + pass self-tests inside an isolated subprocess."""
        ok_code, msg = self.validate_ast(skill.python_code)
        if not ok_code:
            return False, f"Skill code rejected: {msg}"
        if not skill.test_code.strip():
            return False, "Skill rejected: non-empty test_code with assertions is required."
        ok_test, msg_test = self.validate_ast(skill.test_code)
        if not ok_test:
            return False, f"Skill test rejected: {msg_test}"

        resp = self._run_worker(
            {
                "mode": "verify",
                "fn_name": skill.name,
                "python_code": skill.python_code,
                "test_code": skill.test_code,
            }
        )
        if resp.get("ok"):
            return True, "verified"
        return False, str(resp.get("error", "Unknown verification failure"))

    def execute_skill(self, skill: SkillSpec, kwargs: dict[str, Any] | Any) -> tuple[bool, Any, str]:
        """Execute a verified skill with hard wall-clock timeout."""
        resp = self._run_worker(
            {
                "mode": "execute",
                "fn_name": skill.name,
                "python_code": skill.python_code,
                "kwargs": kwargs,
            }
        )
        if resp.get("ok"):
            return True, resp.get("result"), ""
        return False, None, str(resp.get("error", "Execution error"))

    def _run_worker(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _WORKER_SCRIPT],
                input=json.dumps(payload),
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"TimeoutExpired (>{self.timeout_sec}s)"}

        stdout = proc.stdout.strip()
        if not stdout:
            stderr = proc.stderr.strip()[:200]
            return {"ok": False, "error": f"Empty worker response. stderr={stderr}"}
        last_line = stdout.splitlines()[-1]
        try:
            return json.loads(last_line)
        except json.JSONDecodeError:
            return {"ok": False, "error": f"Malformed worker JSON: {last_line[:160]}"}
