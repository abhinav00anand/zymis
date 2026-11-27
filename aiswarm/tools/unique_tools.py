"""Unique high-leverage developer tools for Zymis autonomous agents.

Includes:
- ast_refactor_rewrite: Structural Python AST symbol rewriter with syntax verification.
- dependency_graph_analyzer: Workspace import & blast-radius analyzer (source + affected tests).
- diff_patch_validator: In-memory unified diff applier with pre-flight AST/JSON syntax gate.
- sqlite_semantic_vault: Persistent SQLite key-value & search vault (.zymis/vault.db).
- api_spec_introspection: AST-based FastAPI/router endpoint extractor & safe HTTP probe.
"""

from __future__ import annotations

import ast
import json
import re
import sqlite3
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from aiswarm.tools.base import ToolAccessMode, ToolErrorCode, ToolResult
from aiswarm.tools.security import WorkspaceSecurityPolicy
from aiswarm.utils.compat_log import get_logger

logger = get_logger(__name__)

_SKIP_DIRS: frozenset[str] = frozenset(
    {".git", "__pycache__", "node_modules", ".venv", "venv", "dist", "build", ".pytest_cache"}
)


class _ASTSymbolRenamer(ast.NodeTransformer):
    """Renames matching definitions and Name references in a Python AST."""

    def __init__(self, target_name: str, new_name: str, node_type: str = "any") -> None:
        self.target_name = target_name
        self.new_name = new_name
        self.node_type = node_type.lower()
        self.changes = 0

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        if self.node_type in {"any", "function"} and node.name == self.target_name:
            node.name = self.new_name
            self.changes += 1
        self.generic_visit(node)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        if self.node_type in {"any", "function"} and node.name == self.target_name:
            node.name = self.new_name
            self.changes += 1
        self.generic_visit(node)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        if self.node_type in {"any", "class"} and node.name == self.target_name:
            node.name = self.new_name
            self.changes += 1
        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id == self.target_name:
            node.id = self.new_name
            self.changes += 1
        return node


def _apply_unified_diff(original_lines: list[str], diff_text: str) -> tuple[list[str], int]:
    """Apply a unified diff to original_lines in memory. Returns (new_lines, hunks_applied)."""
    diff_lines = diff_text.splitlines()
    hunk_header_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

    result: list[str] = []
    src_idx = 0
    hunks_applied = 0
    i = 0

    # Skip file headers (--- / +++ / diff --git / index)
    while i < len(diff_lines) and not diff_lines[i].startswith("@@ "):
        i += 1

    if i >= len(diff_lines):
        raise ValueError("No valid unified diff hunk headers (@@ -a,b +c,d @@) found.")

    while i < len(diff_lines):
        line = diff_lines[i]
        if not line.startswith("@@ "):
            i += 1
            continue

        match = hunk_header_re.match(line)
        if not match:
            raise ValueError(f"Malformed hunk header: {line}")

        old_start = int(match.group(1))
        # 1-based line index; if old_start == 0 (empty file), target index is 0
        target_idx = max(0, old_start - 1)
        if target_idx < src_idx:
            raise ValueError(f"Overlapping or out-of-order hunk at line {old_start}")

        # Copy unchanged lines before this hunk
        result.extend(original_lines[src_idx:target_idx])
        src_idx = target_idx
        i += 1
        hunks_applied += 1

        while i < len(diff_lines) and not diff_lines[i].startswith("@@ "):
            hline = diff_lines[i]
            if hline.startswith("\\ No newline"):
                i += 1
                continue
            if not hline:
                # Treat empty line inside hunk as context line ""
                prefix, content = " ", ""
            else:
                prefix, content = hline[0], hline[1:]

            if prefix == " ":
                if src_idx >= len(original_lines) or original_lines[src_idx] != content:
                    actual = original_lines[src_idx] if src_idx < len(original_lines) else "<EOF>"
                    raise ValueError(
                        f"Context mismatch at line {src_idx + 1}: expected {content!r}, got {actual!r}"
                    )
                result.append(original_lines[src_idx])
                src_idx += 1
            elif prefix == "-":
                if src_idx >= len(original_lines) or original_lines[src_idx] != content:
                    actual = original_lines[src_idx] if src_idx < len(original_lines) else "<EOF>"
                    raise ValueError(
                        f"Deletion mismatch at line {src_idx + 1}: expected {content!r}, got {actual!r}"
                    )
                src_idx += 1
            elif prefix == "+":
                result.append(content)
            else:
                raise ValueError(f"Unexpected diff line prefix {prefix!r}: {hline}")
            i += 1

    result.extend(original_lines[src_idx:])
    return result, hunks_applied


class UniqueAgentTools:
    """Unique structural, graph, patch-validation, vault, and API-introspection tools."""

    def __init__(
        self, workspace_root: Path, security_policy: WorkspaceSecurityPolicy | None = None
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.security = security_policy or WorkspaceSecurityPolicy(
            workspace_root=self.workspace_root
        )

    def _resolve_existing(
        self, tool_name: str, file_path: str, *, for_write: bool = False
    ) -> tuple[Path | None, ToolResult | None]:
        """Resolve a workspace-confined file path and verify existence."""
        try:
            target = self.security.resolve_path(file_path, for_write=for_write)
            if not target.exists():
                return None, ToolResult(
                    tool_name=tool_name,
                    success=False,
                    output="",
                    error=f"File not found: {file_path}",
                    metadata={"error_code": ToolErrorCode.FILE_NOT_FOUND.value},
                )
            return target, None
        except Exception as exc:
            return None, ToolResult(
                tool_name=tool_name,
                success=False,
                output="",
                error=str(exc),
                metadata={"error_code": ToolErrorCode.PATH_CONFINEMENT_ERROR.value},
            )

    async def ast_refactor_rewrite(
        self,
        file_path: str,
        target_name: str,
        new_name: str,
        node_type: str = "any",
    ) -> ToolResult:
        """Structurally renames a symbol in a Python file using AST transformation."""
        if not target_name or not new_name:
            return ToolResult(
                tool_name="ast_refactor_rewrite",
                success=False,
                output="",
                error="Both 'target_name' and 'new_name' must be non-empty.",
                metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
            )
        if not new_name.isidentifier():
            return ToolResult(
                tool_name="ast_refactor_rewrite",
                success=False,
                output="",
                error=f"'{new_name}' is not a valid Python identifier.",
                metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
            )

        target, err = self._resolve_existing("ast_refactor_rewrite", file_path, for_write=True)
        if err or target is None:
            return err  # type: ignore[return-value]

        if target.suffix != ".py":
            return ToolResult(
                tool_name="ast_refactor_rewrite",
                success=False,
                output="",
                error="ast_refactor_rewrite only supports Python (.py) files.",
                metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
            )

        try:
            source = target.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(target))
            renamer = _ASTSymbolRenamer(
                target_name=target_name, new_name=new_name, node_type=node_type
            )
            updated_tree = renamer.visit(tree)
            ast.fix_missing_locations(updated_tree)

            if renamer.changes == 0:
                return ToolResult(
                    tool_name="ast_refactor_rewrite",
                    success=True,
                    output=f"No occurrences of '{target_name}' found in {file_path}.",
                    metadata={"occurrences_updated": 0},
                )

            rewritten = ast.unparse(updated_tree) + "\n"
            # Verify rewritten code parses cleanly before writing
            ast.parse(rewritten, filename=str(target))
            target.write_text(rewritten, encoding="utf-8")

            rel = str(target.relative_to(self.workspace_root))
            return ToolResult(
                tool_name="ast_refactor_rewrite",
                success=True,
                output=f"Refactored '{target_name}' -> '{new_name}' in {rel} ({renamer.changes} AST nodes updated).",
                metadata={"occurrences_updated": renamer.changes, "file": rel},
                mutated_files=[rel],
            )
        except SyntaxError as exc:
            return ToolResult(
                tool_name="ast_refactor_rewrite",
                success=False,
                output="",
                error=f"SyntaxError in {file_path} at line {exc.lineno}: {exc.msg}",
                metadata={"error_code": ToolErrorCode.EXECUTION_FAILED.value},
            )
        except Exception as exc:
            return ToolResult(
                tool_name="ast_refactor_rewrite",
                success=False,
                output="",
                error=f"AST refactor failed: {exc}",
                metadata={"error_code": ToolErrorCode.EXECUTION_FAILED.value},
            )

    async def dependency_graph_analyzer(self, target_file: str) -> ToolResult:
        """Analyzes outgoing imports and incoming blast-radius dependents across workspace."""
        target, err = self._resolve_existing("dependency_graph_analyzer", target_file)
        if err or target is None:
            return err  # type: ignore[return-value]

        try:
            rel_target = target.relative_to(self.workspace_root)
        except ValueError:
            rel_target = target

        module_dotted = ".".join(rel_target.with_suffix("").parts)
        if module_dotted.endswith(".__init__"):
            module_dotted = module_dotted[: -len(".__init__")]
        stem_name = target.stem

        outgoing_imports: list[str] = []
        source_dependents: list[str] = []
        affected_tests: list[str] = []

        def _extract_imports(py_path: Path) -> list[str]:
            try:
                tree = ast.parse(py_path.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                return []
            mods: list[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        mods.append(alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods.append(node.module)
                    for alias in node.names:
                        mods.append(f"{node.module}.{alias.name}")
            return mods

        if target.suffix == ".py":
            outgoing_imports = sorted(set(_extract_imports(target)))

        for py_file in self.workspace_root.rglob("*.py"):
            if any(part in _SKIP_DIRS for part in py_file.parts):
                continue
            if py_file.resolve() == target.resolve():
                continue

            imports = _extract_imports(py_file)
            matched = any(
                imp == module_dotted
                or imp.startswith(f"{module_dotted}.")
                or (
                    stem_name != "__init__"
                    and imp.split(".")[-1] == stem_name
                    and "." not in module_dotted
                )
                for imp in imports
            )
            if matched:
                rel_dep = str(py_file.relative_to(self.workspace_root)).replace("\\", "/")
                if "test" in rel_dep.lower():
                    affected_tests.append(rel_dep)
                else:
                    source_dependents.append(rel_dep)

        source_dependents.sort()
        affected_tests.sort()

        lines = [
            f"Dependency Graph for {str(rel_target).replace(chr(92), '/')}:",
            f"  Module: {module_dotted}",
            f"  Outgoing Imports ({len(outgoing_imports)}): {', '.join(outgoing_imports[:15]) or '(none)'}",
            f"  Source Dependents ({len(source_dependents)}): {', '.join(source_dependents) or '(none)'}",
            f"  Affected Tests ({len(affected_tests)}): {', '.join(affected_tests) or '(none)'}",
        ]
        return ToolResult(
            tool_name="dependency_graph_analyzer",
            success=True,
            output="\n".join(lines),
            metadata={
                "module": module_dotted,
                "outgoing_imports": outgoing_imports,
                "source_dependents": source_dependents,
                "affected_tests": affected_tests,
            },
        )

    async def diff_patch_validator(
        self,
        file_path: str,
        unified_diff: str,
        apply: bool = False,
        mode: ToolAccessMode = ToolAccessMode.SURGICAL,
    ) -> ToolResult:
        """Applies a unified diff in memory, validates syntax, and optionally writes to disk."""
        if apply and mode == ToolAccessMode.READ_ONLY:
            return ToolResult(
                tool_name="diff_patch_validator",
                success=False,
                output="",
                error="Applying patches (apply=True) is not permitted in READ_ONLY mode.",
                metadata={"error_code": ToolErrorCode.PERMISSION_DENIED.value},
            )

        target, err = self._resolve_existing("diff_patch_validator", file_path, for_write=apply)
        if err or target is None:
            return err  # type: ignore[return-value]

        try:
            raw_text = target.read_text(encoding="utf-8")
            eol = "\r\n" if "\r\n" in raw_text else "\n"
            original_lines = raw_text.splitlines()
            patched_lines, hunks = _apply_unified_diff(original_lines, unified_diff)
            patched_text = eol.join(patched_lines) + (
                eol if raw_text.endswith(("\n", "\r\n")) else ""
            )

            # Syntax gate before touching disk
            if target.suffix == ".py":
                ast.parse(patched_text, filename=str(target))
            elif target.suffix == ".json":
                json.loads(patched_text)

            rel = str(target.relative_to(self.workspace_root))
            if apply:
                target.write_text(patched_text, encoding="utf-8")
                return ToolResult(
                    tool_name="diff_patch_validator",
                    success=True,
                    output=f"Patch validated ({hunks} hunk(s)) and applied cleanly to {rel}.",
                    metadata={"applied": True, "hunks": hunks, "syntax_valid": True},
                    mutated_files=[rel],
                    is_verification=True,
                )

            return ToolResult(
                tool_name="diff_patch_validator",
                success=True,
                output=f"Dry-run valid: {hunks} hunk(s) apply cleanly to {rel} with valid syntax.",
                metadata={"applied": False, "hunks": hunks, "syntax_valid": True},
                is_verification=True,
            )
        except (ValueError, SyntaxError, json.JSONDecodeError) as exc:
            return ToolResult(
                tool_name="diff_patch_validator",
                success=False,
                output="",
                error=f"Patch validation failed: {exc}",
                metadata={
                    "error_code": ToolErrorCode.EXECUTION_FAILED.value,
                    "syntax_valid": False,
                },
                is_verification=True,
            )

    async def sqlite_semantic_vault(
        self,
        action: str,
        key: str | None = None,
        value: str | None = None,
        query: str | None = None,
        namespace: str = "default",
    ) -> ToolResult:
        """Persistent SQLite key-value & search memory vault at .zymis/vault.db."""
        db_dir = self.workspace_root / ".zymis"
        db_dir.mkdir(parents=True, exist_ok=True)
        db_path = db_dir / "vault.db"

        act = action.strip().lower()
        try:
            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS vault (
                        namespace TEXT NOT NULL,
                        key TEXT NOT NULL,
                        value TEXT NOT NULL,
                        updated_at REAL NOT NULL,
                        PRIMARY KEY (namespace, key)
                    )
                    """
                )

                if act == "set":
                    if not key or value is None:
                        return ToolResult(
                            tool_name="sqlite_semantic_vault",
                            success=False,
                            output="",
                            error="Action 'set' requires both 'key' and 'value'.",
                            metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
                        )
                    conn.execute(
                        """
                        INSERT INTO vault (namespace, key, value, updated_at)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(namespace, key) DO UPDATE SET
                            value = excluded.value,
                            updated_at = excluded.updated_at
                        """,
                        (namespace, key, value, time.time()),
                    )
                    conn.commit()
                    return ToolResult(
                        tool_name="sqlite_semantic_vault",
                        success=True,
                        output=f"Stored [{namespace}/{key}] in SQLite vault.",
                        metadata={"action": "set", "namespace": namespace, "key": key},
                    )

                if act == "get":
                    if not key:
                        return ToolResult(
                            tool_name="sqlite_semantic_vault",
                            success=False,
                            output="",
                            error="Action 'get' requires 'key'.",
                            metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
                        )
                    row = conn.execute(
                        "SELECT value FROM vault WHERE namespace = ? AND key = ?",
                        (namespace, key),
                    ).fetchone()
                    if row is None:
                        return ToolResult(
                            tool_name="sqlite_semantic_vault",
                            success=False,
                            output="",
                            error=f"Key '{key}' not found in namespace '{namespace}'.",
                            metadata={"error_code": ToolErrorCode.NOT_FOUND.value},
                        )
                    return ToolResult(
                        tool_name="sqlite_semantic_vault",
                        success=True,
                        output=row[0],
                        metadata={"action": "get", "namespace": namespace, "key": key},
                    )

                if act == "search":
                    term = f"%{query or ''}%"
                    rows = conn.execute(
                        "SELECT key, value FROM vault WHERE namespace = ? AND (key LIKE ? OR value LIKE ?) ORDER BY updated_at DESC LIMIT 20",
                        (namespace, term, term),
                    ).fetchall()
                    formatted = "\n".join(f"- {k}: {v}" for k, v in rows) or "(no matches)"
                    return ToolResult(
                        tool_name="sqlite_semantic_vault",
                        success=True,
                        output=f"Vault search results ({len(rows)}):\n{formatted}",
                        metadata={"action": "search", "count": len(rows)},
                    )

                if act == "list":
                    rows = conn.execute(
                        "SELECT key FROM vault WHERE namespace = ? ORDER BY key ASC",
                        (namespace,),
                    ).fetchall()
                    keys = [r[0] for r in rows]
                    return ToolResult(
                        tool_name="sqlite_semantic_vault",
                        success=True,
                        output=f"Keys in '{namespace}' ({len(keys)}): {', '.join(keys) or '(empty)'}",
                        metadata={"action": "list", "keys": keys},
                    )

                if act == "delete":
                    if not key:
                        return ToolResult(
                            tool_name="sqlite_semantic_vault",
                            success=False,
                            output="",
                            error="Action 'delete' requires 'key'.",
                            metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
                        )
                    cur = conn.execute(
                        "DELETE FROM vault WHERE namespace = ? AND key = ?",
                        (namespace, key),
                    )
                    conn.commit()
                    return ToolResult(
                        tool_name="sqlite_semantic_vault",
                        success=True,
                        output=f"Deleted {cur.rowcount} record(s) for [{namespace}/{key}].",
                        metadata={"action": "delete", "deleted": cur.rowcount},
                    )

                return ToolResult(
                    tool_name="sqlite_semantic_vault",
                    success=False,
                    output="",
                    error=f"Unsupported vault action '{action}'. Use set, get, search, list, or delete.",
                    metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
                )
        except Exception as exc:
            return ToolResult(
                tool_name="sqlite_semantic_vault",
                success=False,
                output="",
                error=f"SQLite vault error: {exc}",
                metadata={"error_code": ToolErrorCode.EXECUTION_FAILED.value},
            )

    async def api_spec_introspection(
        self,
        file_path: str | None = None,
        base_url: str | None = None,
        test_endpoint: str | None = None,
        method: str = "GET",
    ) -> ToolResult:
        """Introspects FastAPI/router routes via AST and optionally probes a live HTTP endpoint."""
        if not file_path and not (base_url and test_endpoint):
            return ToolResult(
                tool_name="api_spec_introspection",
                success=False,
                output="",
                error="Provide 'file_path' for static AST route inspection, or 'base_url' and 'test_endpoint' for HTTP probe.",
                metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
            )

        routes: list[dict[str, Any]] = []
        output_sections: list[str] = []

        if file_path:
            target, err = self._resolve_existing("api_spec_introspection", file_path)
            if err or target is None:
                return err  # type: ignore[return-value]
            try:
                tree = ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
                http_methods = {
                    "get",
                    "post",
                    "put",
                    "patch",
                    "delete",
                    "options",
                    "head",
                    "websocket",
                }
                for node in ast.walk(tree):
                    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    for dec in node.decorator_list:
                        if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
                            attr = dec.func.attr.lower()
                            if attr in http_methods:
                                route_path = "(dynamic)"
                                if (
                                    dec.args
                                    and isinstance(dec.args[0], ast.Constant)
                                    and isinstance(dec.args[0].value, str)
                                ):
                                    route_path = dec.args[0].value
                                routes.append(
                                    {
                                        "method": attr.upper(),
                                        "path": route_path,
                                        "handler": node.name,
                                        "line": node.lineno,
                                        "docstring": (ast.get_docstring(node) or "").splitlines()[0]
                                        if ast.get_docstring(node)
                                        else "",
                                    }
                                )
                route_lines = [f"Discovered {len(routes)} API route(s) in {file_path}:"]
                for r in routes:
                    route_lines.append(
                        f"  [{r['method']}] {r['path']} -> {r['handler']}() (line {r['line']})"
                    )
                output_sections.append("\n".join(route_lines))
            except SyntaxError as exc:
                return ToolResult(
                    tool_name="api_spec_introspection",
                    success=False,
                    output="",
                    error=f"SyntaxError parsing {file_path}: {exc}",
                    metadata={"error_code": ToolErrorCode.EXECUTION_FAILED.value},
                )

        probe_result: dict[str, Any] | None = None
        if base_url and test_endpoint:
            full_url = f"{base_url.rstrip('/')}/{test_endpoint.lstrip('/')}"
            parsed = urllib.parse.urlparse(full_url)
            if parsed.scheme not in ("http", "https"):
                return ToolResult(
                    tool_name="api_spec_introspection",
                    success=False,
                    output="",
                    error="Disallowed URL scheme: only http and https are permitted.",
                    metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
                )
            try:
                req = urllib.request.Request(full_url, method=method.upper())
                with urllib.request.urlopen(req, timeout=8) as resp:  # nosec B310
                    body = resp.read(2000).decode("utf-8", errors="replace")
                    probe_result = {"url": full_url, "status": resp.status, "body": body}
                    output_sections.append(
                        f"HTTP Probe [{method.upper()} {full_url}] -> Status {resp.status}\n{body}"
                    )
            except Exception as exc:
                return ToolResult(
                    tool_name="api_spec_introspection",
                    success=False,
                    output="\n".join(output_sections),
                    error=f"HTTP probe failed for {full_url}: {exc}",
                    metadata={"error_code": ToolErrorCode.EXECUTION_FAILED.value, "routes": routes},
                )

        return ToolResult(
            tool_name="api_spec_introspection",
            success=True,
            output="\n\n".join(output_sections),
            metadata={"routes": routes, "probe": probe_result},
            is_verification=bool(probe_result),
        )
