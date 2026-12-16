"""Safe, scoped local workspace tools (`list_files`, `read_file`, `grep_search`, `write_file`, `edit_file`, `run_python`, `run_shell`).

Mirrors Claude Code's core developer toolset while generating unified file diffs
for the Desktop UI and enforcing workspace path containment & permission toggles.
"""

from __future__ import annotations

import difflib
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..planner.checkpoint import LongHorizonCheckpoint
from .research_tools import fetch_web_document, profile_tabular_dataset, search_public_knowledge

SKIP_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
        ".pytest_cache",
        ".evogit_desktop",
        ".evogit_state",
        "dist",
        "build",
    }
)


@dataclass
class WorkspacePermissions:
    """Safety gates for unattended General Long-Horizon Task execution."""

    allow_write: bool = True
    allow_shell: bool = True
    allow_network: bool = True
    allow_private_network: bool = False
    command_timeout_sec: float = 20.0


@dataclass
class ToolExecutionResult:
    """Structured tool output with optional unified diff for UI rendering."""

    ok: bool
    tool_name: str
    output: str
    diff: str = ""
    modified_path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class WorkspaceToolset:
    """Executes developer tools strictly scoped inside `workspace_root`."""

    def __init__(
        self,
        workspace_root: Path,
        permissions: WorkspacePermissions | None = None,
        checkpoint: LongHorizonCheckpoint | None = None,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.permissions = permissions or WorkspacePermissions()
        self.checkpoint = checkpoint

    @staticmethod
    def tool_schemas_prompt(permissions: WorkspacePermissions) -> str:
        lines = [
            "- list_files: {\"rel_path\": \".\", \"max_depth\": 2} -> List workspace directory tree.",
            "- read_file: {\"rel_path\": \"path/to/file\", \"start_line\": 1, \"end_line\": 160} -> Read file with line numbers.",
            "- grep_search: {\"pattern\": \"regex\", \"rel_path\": \".\"} -> Search text across workspace files.",
            "- inspect_dataset: {\"rel_path\": \"data.csv\", \"sample_rows\": 5} -> Profile CSV/TSV/JSON/JSONL schema, nulls & numeric stats.",
            "- update_plan_checkpoint: {\"milestone_id\": \"m1\", \"title\": \"...\", \"status\": \"in_progress|done|blocked\", \"note\": \"...\"} -> Track multi-step subgoals.",
            "- record_finding: {\"key\": \"metric_or_citation\", \"value\": \"verified fact\"} -> Pin critical finding against long-horizon context folding.",
        ]
        if permissions.allow_network:
            lines.extend(
                [
                    "- web_search: {\"query\": \"keywords\", \"max_results\": 5} -> Search public technical & encyclopedia knowledge.",
                    "- web_fetch: {\"url\": \"https://...\", \"max_chars\": 5000, \"char_offset\": 0} -> Fetch & convert web page / JSON doc to clean Markdown.",
                ]
            )
        if permissions.allow_write:
            lines.extend(
                [
                    "- write_file: {\"rel_path\": \"path/to/file\", \"content\": \"...\"} -> Create or overwrite file inside workspace.",
                    "- edit_file: {\"rel_path\": \"path/to/file\", \"target\": \"exact old text\", \"replacement\": \"new text\"} -> Surgical edit with diff.",
                ]
            )
        lines.append("- run_python: {\"code\": \"print(1+1)\"} -> Run short Python script in workspace.")
        if permissions.allow_shell:
            lines.append("- run_shell: {\"command\": \"pytest -q\"} -> Run shell command inside workspace.")
        lines.append("- finish_task: {\"summary\": \"Concise final answer & what was verified\"} -> Complete task turn.")
        return "\n".join(lines)

    def available_tool_names(self) -> list[str]:
        names = [
            "list_files",
            "read_file",
            "grep_search",
            "inspect_dataset",
            "update_plan_checkpoint",
            "record_finding",
            "run_python",
            "finish_task",
        ]
        if self.permissions.allow_network:
            names.extend(["web_search", "web_fetch"])
        if self.permissions.allow_write:
            names.extend(["write_file", "edit_file"])
        if self.permissions.allow_shell:
            names.append("run_shell")
        return names

    def execute(self, tool_name: str, args: dict[str, Any]) -> ToolExecutionResult:
        try:
            if tool_name == "list_files":
                return self.list_files(
                    rel_path=str(args.get("rel_path", ".")),
                    max_depth=int(args.get("max_depth", 2)),
                )
            if tool_name == "read_file":
                return self.read_file(
                    rel_path=str(args.get("rel_path", "")),
                    start_line=int(args.get("start_line", 1)),
                    end_line=int(args.get("end_line", 160)),
                )
            if tool_name == "grep_search":
                return self.grep_search(
                    pattern=str(args.get("pattern", "")),
                    rel_path=str(args.get("rel_path", ".")),
                )
            if tool_name == "inspect_dataset":
                target = self.resolve_safe_path(str(args.get("rel_path", "")))
                ok, out, meta = profile_tabular_dataset(
                    target, sample_rows=int(args.get("sample_rows", 5))
                )
                return ToolExecutionResult(ok, "inspect_dataset", out, metadata=meta)
            if tool_name == "web_search":
                if not self.permissions.allow_network:
                    return ToolExecutionResult(False, "web_search", "Network access is disabled in permissions.")
                ok, out, meta = search_public_knowledge(
                    str(args.get("query", "")),
                    max_results=int(args.get("max_results", 5)),
                )
                return ToolExecutionResult(ok, "web_search", out, metadata=meta)
            if tool_name == "web_fetch":
                if not self.permissions.allow_network:
                    return ToolExecutionResult(False, "web_fetch", "Network access is disabled in permissions.")
                ok, out, meta = fetch_web_document(
                    str(args.get("url", "")),
                    max_chars=int(args.get("max_chars", 5000)),
                    char_offset=int(args.get("char_offset", 0)),
                    allow_private_network=self.permissions.allow_private_network,
                )
                return ToolExecutionResult(ok, "web_fetch", out, metadata=meta)
            if tool_name == "update_plan_checkpoint":
                if self.checkpoint is None:
                    self.checkpoint = LongHorizonCheckpoint(episode_id="adhoc", env_id="workspace", domain="general")
                self.checkpoint.update_milestone(
                    milestone_id=str(args.get("milestone_id", "")),
                    title=str(args.get("title", "")),
                    status=str(args.get("status", "in_progress")),
                    note=str(args.get("note", "")),
                )
                return ToolExecutionResult(True, "update_plan_checkpoint", self.checkpoint.format_scratchpad())
            if tool_name == "record_finding":
                if self.checkpoint is None:
                    self.checkpoint = LongHorizonCheckpoint(episode_id="adhoc", env_id="workspace", domain="general")
                self.checkpoint.record_finding(
                    key=str(args.get("key", "")),
                    value=str(args.get("value", "")),
                )
                return ToolExecutionResult(True, "record_finding", self.checkpoint.format_scratchpad())
            if tool_name == "write_file":
                return self.write_file(
                    rel_path=str(args.get("rel_path", "")),
                    content=str(args.get("content", "")),
                )
            if tool_name == "edit_file":
                return self.edit_file(
                    rel_path=str(args.get("rel_path", "")),
                    target=str(args.get("target", "")),
                    replacement=str(args.get("replacement", "")),
                )
            if tool_name == "run_python":
                return self.run_python(code=str(args.get("code", "")))
            if tool_name == "run_shell":
                return self.run_shell(command=str(args.get("command", "")))
            if tool_name == "finish_task":
                return ToolExecutionResult(
                    ok=True,
                    tool_name="finish_task",
                    output=str(args.get("summary", "Task completed.")),
                )
            return ToolExecutionResult(
                ok=False,
                tool_name=tool_name,
                output=f"Unknown tool '{tool_name}'. Available: {self.available_tool_names()}",
            )
        except Exception as exc:
            return ToolExecutionResult(
                ok=False,
                tool_name=tool_name,
                output=f"{type(exc).__name__}: {exc}",
            )

    def resolve_safe_path(self, rel_path: str) -> Path:
        candidate = (self.workspace_root / rel_path).resolve()
        if candidate != self.workspace_root and self.workspace_root not in candidate.parents:
            raise PermissionError(f"Path '{rel_path}' escapes workspace root '{self.workspace_root}'.")
        return candidate

    def list_files(self, rel_path: str = ".", max_depth: int = 2) -> ToolExecutionResult:
        base = self.resolve_safe_path(rel_path)
        if not base.exists():
            return ToolExecutionResult(False, "list_files", f"Path does not exist: {rel_path}")

        entries: list[str] = []
        max_depth = max(1, min(5, max_depth))

        def _walk(curr: Path, depth: int) -> None:
            if depth > max_depth or len(entries) >= 200:
                return
            try:
                children = sorted(curr.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except PermissionError:
                return
            for child in children:
                if child.name in SKIP_DIRS:
                    continue
                rel = child.relative_to(self.workspace_root).as_posix()
                indent = "  " * (depth - 1)
                if child.is_dir():
                    entries.append(f"{indent}{rel}/")
                    _walk(child, depth + 1)
                else:
                    size_kb = child.stat().st_size / 1024.0
                    entries.append(f"{indent}{rel} ({size_kb:.1f} KB)")
                if len(entries) >= 200:
                    break

        _walk(base, 1)
        listing = "\n".join(entries) if entries else "(empty directory)"
        return ToolExecutionResult(True, "list_files", listing, metadata={"count": len(entries)})

    def build_tree_json(self, max_depth: int = 3) -> list[dict[str, Any]]:
        """Return structured workspace file tree for the Desktop App left sidebar."""
        items: list[dict[str, Any]] = []

        def _collect(curr: Path, depth: int) -> None:
            if depth > max_depth or len(items) >= 250:
                return
            try:
                children = sorted(curr.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except OSError:
                return
            for ch in children:
                if ch.name in SKIP_DIRS:
                    continue
                rel = ch.relative_to(self.workspace_root).as_posix()
                items.append(
                    {
                        "path": rel,
                        "name": ch.name,
                        "is_dir": ch.is_dir(),
                        "depth": depth - 1,
                    }
                )
                if ch.is_dir():
                    _collect(ch, depth + 1)

        _collect(self.workspace_root, 1)
        return items

    def read_file(self, rel_path: str, start_line: int = 1, end_line: int = 160) -> ToolExecutionResult:
        target = self.resolve_safe_path(rel_path)
        if not target.is_file():
            return ToolExecutionResult(False, "read_file", f"File not found: {rel_path}")

        raw = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(raw)
        s_idx = max(1, start_line)
        e_idx = min(total, max(s_idx, end_line))
        numbered = [f"{ln:4d} | {raw[ln - 1]}" for ln in range(s_idx, e_idx + 1)]
        header = f"# {rel_path} (lines {s_idx}-{e_idx} of {total})\n"
        return ToolExecutionResult(True, "read_file", header + "\n".join(numbered))

    def grep_search(self, pattern: str, rel_path: str = ".") -> ToolExecutionResult:
        if not pattern:
            return ToolExecutionResult(False, "grep_search", "Empty search pattern.")
        base = self.resolve_safe_path(rel_path)
        regex = re.compile(pattern, re.IGNORECASE)
        matches: list[str] = []

        files = [base] if base.is_file() else base.rglob("*")
        for fp in files:
            if len(matches) >= 60:
                break
            if not fp.is_file() or any(part in SKIP_DIRS for part in fp.parts):
                continue
            if fp.stat().st_size > 512_000:
                continue
            try:
                lines = fp.read_text(encoding="utf-8").splitlines()
            except Exception:
                continue
            rel = fp.relative_to(self.workspace_root).as_posix()
            for idx, line in enumerate(lines, 1):
                if regex.search(line):
                    matches.append(f"{rel}:{idx}: {line.strip()[:140]}")
                    if len(matches) >= 60:
                        break

        if not matches:
            return ToolExecutionResult(True, "grep_search", f"No matches found for '{pattern}'.")
        return ToolExecutionResult(True, "grep_search", "\n".join(matches))

    def write_file(self, rel_path: str, content: str) -> ToolExecutionResult:
        if not self.permissions.allow_write:
            return ToolExecutionResult(False, "write_file", "Write permission is disabled in safety settings.")
        target = self.resolve_safe_path(rel_path)
        old_lines = (
            target.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            if target.exists()
            else []
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        new_lines = content.splitlines(keepends=True)
        diff = "".join(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
                n=3,
            )
        )
        rel_norm = target.relative_to(self.workspace_root).as_posix()
        return ToolExecutionResult(
            ok=True,
            tool_name="write_file",
            output=f"Wrote {len(content)} chars ({len(new_lines)} lines) to {rel_norm}.",
            diff=diff[:6000],
            modified_path=rel_norm,
        )

    def edit_file(self, rel_path: str, target: str, replacement: str) -> ToolExecutionResult:
        if not self.permissions.allow_write:
            return ToolExecutionResult(False, "edit_file", "Write permission is disabled in safety settings.")
        fp = self.resolve_safe_path(rel_path)
        if not fp.is_file():
            return ToolExecutionResult(False, "edit_file", f"File not found: {rel_path}")
        if not target:
            return ToolExecutionResult(False, "edit_file", "Target string for edit_file must be non-empty.")

        original = fp.read_text(encoding="utf-8", errors="replace")
        if target not in original:
            return ToolExecutionResult(
                False,
                "edit_file",
                f"Exact target text not found in {rel_path}. Read the file first to verify exact whitespace.",
            )
        updated = original.replace(target, replacement, 1)
        fp.write_text(updated, encoding="utf-8")
        diff = "".join(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
                n=3,
            )
        )
        rel_norm = fp.relative_to(self.workspace_root).as_posix()
        return ToolExecutionResult(
            ok=True,
            tool_name="edit_file",
            output=f"Applied surgical edit to {rel_norm}.",
            diff=diff[:6000],
            modified_path=rel_norm,
        )

    def run_python(self, code: str) -> ToolExecutionResult:
        if not code.strip():
            return ToolExecutionResult(False, "run_python", "Empty Python code.")
        env = dict(os.environ)
        src_candidate = self.workspace_root / "src"
        extra_path = f"{src_candidate}{os.pathsep}{self.workspace_root}"
        env["PYTHONPATH"] = f"{extra_path}{os.pathsep}{env.get('PYTHONPATH', '')}"
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=str(self.workspace_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=self.permissions.command_timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return ToolExecutionResult(
                False,
                "run_python",
                f"Python execution timed out after {self.permissions.command_timeout_sec}s.",
            )

        combined = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
        return ToolExecutionResult(
            ok=(proc.returncode == 0),
            tool_name="run_python",
            output=f"[exit={proc.returncode}]\n{combined[:4000] or '(no output)'}",
        )

    def run_shell(self, command: str) -> ToolExecutionResult:
        if not self.permissions.allow_shell:
            return ToolExecutionResult(False, "run_shell", "Shell execution is disabled in safety settings.")
        if not command.strip():
            return ToolExecutionResult(False, "run_shell", "Empty shell command.")
        try:
            proc = subprocess.run(
                command,
                cwd=str(self.workspace_root),
                shell=True,
                capture_output=True,
                text=True,
                timeout=self.permissions.command_timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return ToolExecutionResult(
                False,
                "run_shell",
                f"Command timed out after {self.permissions.command_timeout_sec}s.",
            )

        combined = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
        return ToolExecutionResult(
            ok=(proc.returncode == 0),
            tool_name="run_shell",
            output=f"[exit={proc.returncode}]\n{combined[:4000] or '(no output)'}",
        )
