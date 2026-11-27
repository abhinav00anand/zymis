"""Workspace-confined search tools: file_search and grep_search."""

from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path
from typing import Any

from aiswarm.rag.repository_indexer import _SKIP_DIRS, GitIgnoreMatcher
from aiswarm.tools.base import ToolAccessMode, ToolErrorCode, ToolResult, ToolSpec
from aiswarm.tools.security import _SENSITIVE_DIRS, WorkspaceSecurityPolicy, _is_junction_or_symlink

_DEFAULT_MAX_RESULTS = 100
_HARD_MAX_RESULTS = 1_000
_MAX_GREP_FILE_BYTES = 2_000_000
_MAX_LINE_PREVIEW_CHARS = 500
_SKIP_DIRS_LOWER: frozenset[str] = frozenset(item.lower() for item in _SKIP_DIRS)


def _is_int_arg(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    normalized = pattern.replace("\\", "/").lstrip("/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    parts: list[str] = ["^"]
    i = 0
    length = len(normalized)
    while i < length:
        if normalized[i : i + 3] == "**/":
            parts.append("(?:.*/)?")
            i += 3
        elif normalized[i : i + 2] == "**":
            parts.append(".*")
            i += 2
        elif normalized[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif normalized[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(normalized[i]))
            i += 1
    parts.append("$")
    flags = re.IGNORECASE if os.name == "nt" else 0
    return re.compile("".join(parts), flags)


def _matches_pattern(rel_posix: str, filename: str, pattern: str) -> bool:
    normalized = pattern.replace("\\", "/").strip()
    if not normalized or normalized == "*":
        return True
    if "/" not in normalized and "**" not in normalized:
        return fnmatch.fnmatch(filename, normalized)
    return bool(_glob_to_regex(normalized).match(rel_posix))


def _iter_workspace_files(
    security: WorkspaceSecurityPolicy,
    start_path: Path,
    *,
    respect_gitignore: bool = True,
) -> list[tuple[Path, str]]:
    gitignore = GitIgnoreMatcher(security.workspace_root) if respect_gitignore else None

    if start_path.is_file():
        if security.is_secret_path(start_path):
            return []
        if gitignore is not None and gitignore.is_ignored(start_path):
            return []
        return [(start_path, security.relative_posix(start_path))]

    results: list[tuple[Path, str]] = []
    for root_str, dirnames, filenames in os.walk(start_path, topdown=True, followlinks=False):
        current = Path(root_str)

        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            if dirname.lower() in _SKIP_DIRS_LOWER or dirname.lower() in _SENSITIVE_DIRS:
                continue
            dir_path = current / dirname
            if _is_junction_or_symlink(dir_path):
                continue
            if gitignore is not None and gitignore.is_ignored(dir_path):
                continue
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            file_path = current / filename
            if _is_junction_or_symlink(file_path):
                try:
                    resolved = file_path.resolve()
                except OSError:
                    continue
                if not resolved.is_relative_to(security.workspace_root):
                    continue
            else:
                resolved = file_path

            if security.is_secret_path(file_path) or security.is_secret_path(resolved):
                continue
            if gitignore is not None and gitignore.is_ignored(file_path):
                continue

            try:
                rel_posix = file_path.relative_to(security.workspace_root).as_posix()
            except ValueError:
                rel_posix = security.relative_posix(resolved)
            results.append((resolved, rel_posix))

    results.sort(key=lambda item: item[1])
    return results


async def execute_file_search(
    security: WorkspaceSecurityPolicy,
    arguments: dict[str, Any],
    mode: ToolAccessMode,
) -> ToolResult:
    """Search workspace files by glob pattern while respecting .gitignore and secret exclusions."""
    _ = mode
    pattern = arguments.get("pattern", "*")
    raw_path = arguments.get("path", ".")
    max_results = arguments.get("max_results", _DEFAULT_MAX_RESULTS)
    respect_gitignore = arguments.get("respect_gitignore", True)

    if not isinstance(pattern, str):
        return ToolResult(
            tool_name="file_search",
            success=False,
            output="",
            error="Argument 'pattern' must be a string.",
            metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
        )
    if not isinstance(raw_path, str):
        return ToolResult(
            tool_name="file_search",
            success=False,
            output="",
            error="Argument 'path' must be a string.",
            metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
        )
    if not _is_int_arg(max_results) or max_results < 1:
        return ToolResult(
            tool_name="file_search",
            success=False,
            output="",
            error="Argument 'max_results' must be an integer >= 1.",
            metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
        )
    if not isinstance(respect_gitignore, bool):
        return ToolResult(
            tool_name="file_search",
            success=False,
            output="",
            error="Argument 'respect_gitignore' must be a boolean.",
            metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
        )

    capped_max = min(max_results, _HARD_MAX_RESULTS)
    start_path = security.resolve_path(
        raw_path, allow_root=True, check_secret=True, for_write=False
    )

    if not start_path.exists():
        rel_missing = security.relative_posix(start_path)
        return ToolResult(
            tool_name="file_search",
            success=False,
            output="",
            error=f"Search path not found: '{rel_missing}'.",
            metadata={"error_code": ToolErrorCode.FILE_NOT_FOUND.value},
        )

    files = _iter_workspace_files(security, start_path, respect_gitignore=respect_gitignore)
    matched = [
        rel_posix
        for file_path, rel_posix in files
        if _matches_pattern(rel_posix, file_path.name, pattern)
    ]
    total_matched = len(matched)
    returned = matched[:capped_max]

    return ToolResult(
        tool_name="file_search",
        success=True,
        output="\n".join(returned),
        metadata={
            "path": security.relative_posix(start_path),
            "pattern": pattern,
            "matched_count": total_matched,
            "returned_count": len(returned),
            "truncated": total_matched > capped_max,
        },
    )


async def execute_grep_search(
    security: WorkspaceSecurityPolicy,
    arguments: dict[str, Any],
    mode: ToolAccessMode,
) -> ToolResult:
    """Search file contents in the workspace using regex or literal matching."""
    _ = mode
    pattern = arguments.get("pattern")
    raw_path = arguments.get("path", ".")
    glob_filter = arguments.get("glob")
    case_sensitive = arguments.get("case_sensitive", True)
    is_regex = arguments.get("is_regex", True)
    max_matches = arguments.get("max_matches", _DEFAULT_MAX_RESULTS)
    respect_gitignore = arguments.get("respect_gitignore", True)

    if not isinstance(pattern, str) or not pattern:
        return ToolResult(
            tool_name="grep_search",
            success=False,
            output="",
            error="Argument 'pattern' must be a non-empty string.",
            metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
        )
    if not isinstance(raw_path, str):
        return ToolResult(
            tool_name="grep_search",
            success=False,
            output="",
            error="Argument 'path' must be a string.",
            metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
        )
    if glob_filter is not None and not isinstance(glob_filter, str):
        return ToolResult(
            tool_name="grep_search",
            success=False,
            output="",
            error="Argument 'glob' must be a string when provided.",
            metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
        )
    if not isinstance(case_sensitive, bool):
        return ToolResult(
            tool_name="grep_search",
            success=False,
            output="",
            error="Argument 'case_sensitive' must be a boolean.",
            metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
        )
    if not isinstance(is_regex, bool):
        return ToolResult(
            tool_name="grep_search",
            success=False,
            output="",
            error="Argument 'is_regex' must be a boolean.",
            metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
        )
    if not _is_int_arg(max_matches) or max_matches < 1:
        return ToolResult(
            tool_name="grep_search",
            success=False,
            output="",
            error="Argument 'max_matches' must be an integer >= 1.",
            metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
        )
    if not isinstance(respect_gitignore, bool):
        return ToolResult(
            tool_name="grep_search",
            success=False,
            output="",
            error="Argument 'respect_gitignore' must be a boolean.",
            metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
        )

    flags = 0 if case_sensitive else re.IGNORECASE
    regex_source = pattern if is_regex else re.escape(pattern)
    try:
        compiled = re.compile(regex_source, flags)
    except re.error as exc:
        return ToolResult(
            tool_name="grep_search",
            success=False,
            output="",
            error=f"Invalid regular expression: {exc}",
            metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
        )

    capped_matches = min(max_matches, _HARD_MAX_RESULTS)
    start_path = security.resolve_path(
        raw_path, allow_root=True, check_secret=True, for_write=False
    )

    if not start_path.exists():
        rel_missing = security.relative_posix(start_path)
        return ToolResult(
            tool_name="grep_search",
            success=False,
            output="",
            error=f"Search path not found: '{rel_missing}'.",
            metadata={"error_code": ToolErrorCode.FILE_NOT_FOUND.value},
        )

    files = _iter_workspace_files(security, start_path, respect_gitignore=respect_gitignore)
    if glob_filter:
        files = [
            (file_path, rel_posix)
            for file_path, rel_posix in files
            if _matches_pattern(rel_posix, file_path.name, glob_filter)
        ]

    matches: list[str] = []
    files_searched = 0
    truncated = False

    for file_path, rel_posix in files:
        try:
            if file_path.stat().st_size > _MAX_GREP_FILE_BYTES:
                continue
            with file_path.open("rb") as handle:
                sample = handle.read(8192)
                if b"\x00" in sample:
                    continue
                remainder = handle.read()
        except OSError:
            continue

        files_searched += 1
        raw_bytes = sample + remainder
        if b"\x00" in raw_bytes:
            continue

        text = security.scrub_text(raw_bytes.decode("utf-8", errors="replace"))
        for lineno, line in enumerate(text.splitlines(), start=1):
            if compiled.search(line):
                if len(matches) >= capped_matches:
                    truncated = True
                    break
                preview = line[:_MAX_LINE_PREVIEW_CHARS]
                matches.append(f"{rel_posix}:{lineno}:{preview}")

        if truncated:
            break

    return ToolResult(
        tool_name="grep_search",
        success=True,
        output="\n".join(matches),
        metadata={
            "path": security.relative_posix(start_path),
            "match_count": len(matches),
            "files_searched": files_searched,
            "truncated": truncated,
        },
    )


def build_search_specs(security: WorkspaceSecurityPolicy) -> list[ToolSpec]:
    """Construct ToolSpec definitions for file_search and grep_search."""

    async def _file_search_handler(arguments: dict[str, Any], mode: ToolAccessMode) -> ToolResult:
        return await execute_file_search(security, arguments, mode)

    async def _grep_search_handler(arguments: dict[str, Any], mode: ToolAccessMode) -> ToolResult:
        return await execute_grep_search(security, arguments, mode)

    return [
        ToolSpec(
            name="file_search",
            description=(
                "Find files in the workspace matching a glob pattern while excluding secret "
                "files and respecting .gitignore."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "default": "*",
                        "description": "Glob pattern such as '*.py' or 'aiswarm/**/*.py'.",
                    },
                    "path": {
                        "type": "string",
                        "default": ".",
                        "description": "Directory or file path inside the workspace.",
                    },
                    "max_results": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": _HARD_MAX_RESULTS,
                        "default": _DEFAULT_MAX_RESULTS,
                        "description": "Maximum number of file paths to return.",
                    },
                    "respect_gitignore": {
                        "type": "boolean",
                        "default": True,
                        "description": "Honor .gitignore rules when walking the workspace.",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
            allowed_modes=frozenset({ToolAccessMode.READ_ONLY, ToolAccessMode.SURGICAL}),
            is_mutating=False,
            handler=_file_search_handler,
        ),
        ToolSpec(
            name="grep_search",
            description=(
                "Search UTF-8 text files inside the workspace for a regex or literal pattern, "
                "returning scrubbed file:line:text matches."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regular expression or literal string to search for.",
                    },
                    "path": {
                        "type": "string",
                        "default": ".",
                        "description": "Directory or single file inside the workspace.",
                    },
                    "glob": {
                        "type": "string",
                        "description": "Optional filename or path glob filter (e.g. '*.py').",
                    },
                    "case_sensitive": {
                        "type": "boolean",
                        "default": True,
                        "description": "Perform case-sensitive matching when True.",
                    },
                    "is_regex": {
                        "type": "boolean",
                        "default": True,
                        "description": "Treat pattern as a regular expression when True.",
                    },
                    "max_matches": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": _HARD_MAX_RESULTS,
                        "default": _DEFAULT_MAX_RESULTS,
                        "description": "Maximum number of matching lines to return.",
                    },
                    "respect_gitignore": {
                        "type": "boolean",
                        "default": True,
                        "description": "Honor .gitignore rules when searching directories.",
                    },
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
            allowed_modes=frozenset({ToolAccessMode.READ_ONLY, ToolAccessMode.SURGICAL}),
            is_mutating=False,
            handler=_grep_search_handler,
        ),
    ]
