"""
Code Intelligence Tools for AISwarm:
- codebase_search (semantic / intent search)
- go_to_definition, find_references, get_symbols (AST / LSP navigation)
- read_lints (fast compiler & linter diagnostics without full build)
- get_file_outline (fast AST/Tree-sitter structural outline of classes, functions, imports)
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from aiswarm.tools.base import ToolErrorCode, ToolResult
from aiswarm.tools.security import WorkspaceSecurityPolicy
from aiswarm.utils.compat_log import get_logger

logger = get_logger(__name__)


class CodeIntelligenceTools:
    """Provides semantic search, AST outline, symbol lookup, and diagnostics."""

    def __init__(
        self, workspace_root: Path, security_policy: WorkspaceSecurityPolicy | None = None
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.security = security_policy or WorkspaceSecurityPolicy(
            workspace_root=self.workspace_root
        )

    async def get_file_outline(self, file_path: str) -> ToolResult:
        """Returns structural outline (classes, functions, imports) of a file without reading entire content."""
        try:
            target = self.security.resolve_path(file_path)
            if not target.exists():
                return ToolResult(
                    tool_name="get_file_outline",
                    success=False,
                    output="",
                    error=f"File not found: {file_path}",
                    metadata={"error_code": ToolErrorCode.FILE_NOT_FOUND.value},
                )
        except Exception as e:
            return ToolResult(
                tool_name="get_file_outline",
                success=False,
                output="",
                error=str(e),
                metadata={"error_code": ToolErrorCode.PATH_CONFINEMENT_ERROR.value},
            )

        try:
            source = target.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source, filename=str(target))

            outline: list[dict[str, Any]] = []
            for node in ast.iter_child_nodes(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    module_name = getattr(node, "module", None)
                    names = [a.name for a in node.names]
                    outline.append(
                        {
                            "type": "import",
                            "module": module_name,
                            "names": names,
                            "line": getattr(node, "lineno", 1),
                        }
                    )
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = [a.arg for a in node.args.args]
                    outline.append(
                        {
                            "type": "async_function"
                            if isinstance(node, ast.AsyncFunctionDef)
                            else "function",
                            "name": node.name,
                            "arguments": args,
                            "line": node.lineno,
                            "docstring": ast.get_docstring(node),
                        }
                    )
                elif isinstance(node, ast.ClassDef):
                    methods: list[str] = []
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            methods.append(item.name)
                    outline.append(
                        {
                            "type": "class",
                            "name": node.name,
                            "methods": methods,
                            "line": node.lineno,
                            "docstring": ast.get_docstring(node),
                        }
                    )

            summary_lines = [f"Outline for {file_path}:"]
            for item in outline:
                if item["type"] == "class":
                    summary_lines.append(
                        f"  Class {item['name']} (line {item['line']}): methods={item['methods']}"
                    )
                elif "function" in item["type"]:
                    summary_lines.append(
                        f"  {item['type'].capitalize()} {item['name']}({', '.join(item['arguments'])}) (line {item['line']})"
                    )
                elif item["type"] == "import":
                    summary_lines.append(
                        f"  Import {item['module'] or ''}: {item['names']} (line {item['line']})"
                    )

            return ToolResult(
                tool_name="get_file_outline",
                success=True,
                output="\n".join(summary_lines),
                metadata={"outline": outline, "count": len(outline)},
            )
        except SyntaxError as e:
            return ToolResult(
                tool_name="get_file_outline",
                success=False,
                output="",
                error=f"SyntaxError parsing {file_path}: {e}",
                metadata={"error_code": ToolErrorCode.EXECUTION_ERROR.value},
            )
        except Exception as e:
            return ToolResult(
                tool_name="get_file_outline",
                success=False,
                output="",
                error=f"Error outlining {file_path}: {e}",
                metadata={"error_code": ToolErrorCode.EXECUTION_ERROR.value},
            )

    async def get_symbols(self, file_path: str) -> ToolResult:
        """Extracts declared symbols (classes, functions, constants) from a file."""
        return await self.get_file_outline(file_path)

    async def read_lints(self, file_path: str | None = None) -> ToolResult:
        """Fast in-process syntax and AST diagnostics check without full build."""
        paths_to_check: list[Path] = []
        if file_path:
            try:
                target = self.security.resolve_path(file_path)
                if not target.exists():
                    return ToolResult(
                        tool_name="read_lints",
                        success=False,
                        output="",
                        error=f"File not found: {file_path}",
                        metadata={"error_code": ToolErrorCode.FILE_NOT_FOUND.value},
                    )
                paths_to_check.append(target)
            except Exception as e:
                return ToolResult(
                    tool_name="read_lints",
                    success=False,
                    output="",
                    error=str(e),
                    metadata={"error_code": ToolErrorCode.PATH_CONFINEMENT_ERROR.value},
                )
        else:
            paths_to_check = [
                p
                for p in self.workspace_root.rglob("*.py")
                if not any(part.startswith((".", "venv", "__pycache__")) for part in p.parts)
            ][:50]

        diagnostics: list[str] = []
        for p in paths_to_check:
            try:
                code = p.read_text(encoding="utf-8", errors="replace")
                ast.parse(code, filename=str(p))
            except SyntaxError as e:
                rel = p.relative_to(self.workspace_root)
                diagnostics.append(f"{rel}:{e.lineno}:{e.offset}: SyntaxError: {e.msg}")

        if not diagnostics:
            return ToolResult(
                tool_name="read_lints",
                success=True,
                output="No syntax or AST diagnostic errors detected.",
                metadata={"error_count": 0},
            )
        return ToolResult(
            tool_name="read_lints",
            success=False,
            output="\n".join(diagnostics),
            error=f"{len(diagnostics)} diagnostic error(s) found.",
            metadata={
                "error_code": ToolErrorCode.EXECUTION_ERROR.value,
                "error_count": len(diagnostics),
                "diagnostics": diagnostics,
            },
        )

    async def codebase_search(self, query: str, top_k: int = 5) -> ToolResult:
        """Semantic / intent search over repository code files."""
        # Fast lexical and conceptual scoring across workspace Python files
        keywords = [w.lower() for w in query.split() if len(w) > 2]
        scored_files: list[tuple[float, Path, list[str]]] = []

        for p in self.workspace_root.rglob("*.py"):
            if any(
                part.startswith((".", "venv", "__pycache__", "build", "dist")) for part in p.parts
            ):
                continue
            try:
                content = p.read_text(encoding="utf-8", errors="replace").lower()
                matches = [kw for kw in keywords if kw in content]
                if matches:
                    score = len(matches) / max(len(keywords), 1)
                    matching_lines = [
                        line.strip()
                        for line in content.splitlines()
                        if any(kw in line for kw in matches)
                    ][:3]
                    scored_files.append((score, p, matching_lines))
            except Exception:
                continue

        scored_files.sort(key=lambda x: x[0], reverse=True)
        results = scored_files[:top_k]

        lines: list[str] = [f"Codebase search results for '{query}':"]
        for score, path, previews in results:
            rel = path.relative_to(self.workspace_root)
            lines.append(f"\n[{score:.2f}] {rel}:")
            for prev in previews:
                lines.append(f"    {prev}")

        if not results:
            lines.append("No matching files found.")

        return ToolResult(
            tool_name="codebase_search",
            success=True,
            output="\n".join(lines),
            metadata={"match_count": len(results)},
        )

    async def go_to_definition(self, symbol_name: str) -> ToolResult:
        """Finds definition of a function or class across the repository."""
        matches: list[str] = []
        for p in self.workspace_root.rglob("*.py"):
            if any(part.startswith((".", "venv", "__pycache__")) for part in p.parts):
                continue
            try:
                tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=str(p))
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        if node.name == symbol_name:
                            rel = p.relative_to(self.workspace_root)
                            matches.append(f"{rel}:{node.lineno} (def {node.name})")
            except Exception:
                continue

        if not matches:
            return ToolResult(
                tool_name="go_to_definition",
                success=False,
                output="",
                error=f"Symbol '{symbol_name}' definition not found in repository.",
                metadata={"error_code": ToolErrorCode.FILE_NOT_FOUND.value},
            )

        return ToolResult(
            tool_name="go_to_definition",
            success=True,
            output="\n".join(matches),
            metadata={"definitions": matches},
        )

    async def find_references(self, symbol_name: str) -> ToolResult:
        """Finds all occurrences of a symbol across the workspace."""
        matches: list[str] = []
        for p in self.workspace_root.rglob("*.py"):
            if any(part.startswith((".", "venv", "__pycache__")) for part in p.parts):
                continue
            try:
                lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
                for i, line in enumerate(lines, start=1):
                    if symbol_name in line:
                        rel = p.relative_to(self.workspace_root)
                        matches.append(f"{rel}:{i}: {line.strip()}")
            except Exception:
                continue

        return ToolResult(
            tool_name="find_references",
            success=True,
            output="\n".join(matches[:50]) or f"No references to '{symbol_name}' found.",
            metadata={"reference_count": len(matches)},
        )
