"""Workspace-confined filesystem tools: read_file, edit_file, and write_file."""

from __future__ import annotations

import difflib
import tempfile
from pathlib import Path
from typing import Any

from aiswarm.tools.base import ToolAccessMode, ToolErrorCode, ToolResult, ToolSpec
from aiswarm.tools.security import WorkspaceSecurityPolicy

_DEFAULT_READ_MAX_BYTES = 256_000
_HARD_READ_MAX_BYTES = 1_000_000
_HARD_FILE_SIZE_BYTES = 20_000_000
_MAX_DIFF_CHARS = 8_192


def _is_int_arg(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _atomic_write_bytes(target: Path, data: bytes, prefix: str) -> None:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=prefix,
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
        tmp_path.replace(target)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _error_result(tool_name: str, message: str, code: ToolErrorCode) -> ToolResult:
    return ToolResult(
        tool_name=tool_name,
        success=False,
        output="",
        error=message,
        metadata={"error_code": code.value},
    )


async def execute_read_file(
    security: WorkspaceSecurityPolicy,
    arguments: dict[str, Any],
    mode: ToolAccessMode,
) -> ToolResult:
    """Read UTF-8 text from a workspace file with optional 1-indexed inclusive line slicing."""
    _ = mode  # Allowed in both READ_ONLY and SURGICAL
    raw_path = arguments.get("path")
    if not isinstance(raw_path, str):
        return _error_result(
            "read_file", "Argument 'path' must be a string.", ToolErrorCode.INVALID_ARGUMENTS
        )

    start_line = arguments.get("start_line")
    end_line = arguments.get("end_line")
    max_bytes_raw = arguments.get("max_bytes", _DEFAULT_READ_MAX_BYTES)

    if start_line is not None and (not _is_int_arg(start_line) or start_line < 1):
        return _error_result(
            "read_file",
            "Argument 'start_line' must be an integer >= 1.",
            ToolErrorCode.INVALID_ARGUMENTS,
        )
    if end_line is not None and (not _is_int_arg(end_line) or end_line < 1):
        return _error_result(
            "read_file",
            "Argument 'end_line' must be an integer >= 1.",
            ToolErrorCode.INVALID_ARGUMENTS,
        )
    if start_line is not None and end_line is not None and end_line < start_line:
        return _error_result(
            "read_file",
            f"Argument 'end_line' ({end_line}) must be >= 'start_line' ({start_line}).",
            ToolErrorCode.INVALID_ARGUMENTS,
        )
    if not _is_int_arg(max_bytes_raw) or max_bytes_raw < 1:
        return _error_result(
            "read_file",
            "Argument 'max_bytes' must be a positive integer.",
            ToolErrorCode.INVALID_ARGUMENTS,
        )
    max_bytes = min(max_bytes_raw, _HARD_READ_MAX_BYTES)

    resolved = security.resolve_path(raw_path, allow_root=False, check_secret=True, for_write=False)
    rel_path = security.relative_posix(resolved)

    if not resolved.exists():
        return _error_result(
            "read_file", f"File not found: '{rel_path}'.", ToolErrorCode.FILE_NOT_FOUND
        )
    if resolved.is_dir():
        return _error_result(
            "read_file", f"Path '{rel_path}' is a directory.", ToolErrorCode.IS_A_DIRECTORY
        )

    file_size = resolved.stat().st_size
    if file_size > _HARD_FILE_SIZE_BYTES:
        return _error_result(
            "read_file",
            (
                f"File '{rel_path}' exceeds maximum readable file size "
                f"({file_size} bytes > {_HARD_FILE_SIZE_BYTES} bytes)."
            ),
            ToolErrorCode.INVALID_ARGUMENTS,
        )

    raw_bytes = resolved.read_bytes()
    if b"\x00" in raw_bytes[:8192] or b"\x00" in raw_bytes:
        return _error_result(
            "read_file", f"Cannot read binary file '{rel_path}'.", ToolErrorCode.BINARY_FILE
        )

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return _error_result(
            "read_file",
            f"Cannot read non-UTF-8 or binary file '{rel_path}'.",
            ToolErrorCode.BINARY_FILE,
        )

    scrubbed_text = security.scrub_text(text)
    lines = scrubbed_text.splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return ToolResult(
            tool_name="read_file",
            success=True,
            output="",
            metadata={
                "path": rel_path,
                "total_lines": 0,
                "start_line": 0,
                "end_line": 0,
                "truncated": False,
                "bytes_returned": 0,
            },
        )

    actual_start = start_line if start_line is not None else 1
    if actual_start > total_lines:
        return ToolResult(
            tool_name="read_file",
            success=False,
            output="",
            error=(
                f"start_line ({actual_start}) exceeds total lines ({total_lines}) in '{rel_path}'."
            ),
            metadata={
                "error_code": ToolErrorCode.INVALID_ARGUMENTS.value,
                "path": rel_path,
                "total_lines": total_lines,
            },
        )

    actual_end = min(end_line if end_line is not None else total_lines, total_lines)
    formatted_lines = [
        f"{lineno:>4} | {lines[lineno - 1]}" for lineno in range(actual_start, actual_end + 1)
    ]
    scrubbed_output = "\n".join(formatted_lines)

    encoded = scrubbed_output.encode("utf-8")
    truncated = False
    final_output = scrubbed_output
    if len(encoded) > max_bytes:
        truncated = True
        clipped = encoded[:max_bytes].decode("utf-8", errors="ignore")
        final_output = f"{clipped}\n... [truncated at {max_bytes} bytes]"

    return ToolResult(
        tool_name="read_file",
        success=True,
        output=final_output,
        metadata={
            "path": rel_path,
            "total_lines": total_lines,
            "start_line": actual_start,
            "end_line": actual_end,
            "truncated": truncated,
            "bytes_returned": len(final_output.encode("utf-8")),
        },
    )


async def execute_edit_file(
    security: WorkspaceSecurityPolicy,
    arguments: dict[str, Any],
    mode: ToolAccessMode,
) -> ToolResult:
    """Perform an exact search-and-replace edit on a workspace file (SURGICAL mode only)."""
    if mode != ToolAccessMode.SURGICAL:
        return _error_result(
            "edit_file",
            "edit_file is only permitted in SURGICAL mode.",
            ToolErrorCode.PERMISSION_DENIED,
        )

    raw_path = arguments.get("path")
    old_text = arguments["old_text"] if "old_text" in arguments else arguments.get("target_text")
    new_text = (
        arguments["new_text"] if "new_text" in arguments else arguments.get("replacement_text")
    )
    replace_all = arguments.get("replace_all", False)

    if not isinstance(raw_path, str):
        return _error_result(
            "edit_file", "Argument 'path' must be a string.", ToolErrorCode.INVALID_ARGUMENTS
        )
    if not isinstance(old_text, str) or not old_text:
        return _error_result(
            "edit_file",
            "Argument 'old_text' must be a non-empty string.",
            ToolErrorCode.INVALID_ARGUMENTS,
        )
    if not isinstance(new_text, str):
        return _error_result(
            "edit_file", "Argument 'new_text' must be a string.", ToolErrorCode.INVALID_ARGUMENTS
        )
    if not isinstance(replace_all, bool):
        return _error_result(
            "edit_file",
            "Argument 'replace_all' must be a boolean.",
            ToolErrorCode.INVALID_ARGUMENTS,
        )

    resolved = security.resolve_path(raw_path, allow_root=False, check_secret=True, for_write=True)
    rel_path = security.relative_posix(resolved)

    if not resolved.exists():
        return _error_result(
            "edit_file", f"File not found: '{rel_path}'.", ToolErrorCode.FILE_NOT_FOUND
        )
    if resolved.is_dir():
        return _error_result(
            "edit_file", f"Path '{rel_path}' is a directory.", ToolErrorCode.IS_A_DIRECTORY
        )

    raw_bytes = resolved.read_bytes()
    if b"\x00" in raw_bytes:
        return _error_result(
            "edit_file", f"Cannot edit binary file '{rel_path}'.", ToolErrorCode.BINARY_FILE
        )

    try:
        original = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return _error_result(
            "edit_file",
            f"Cannot edit non-UTF-8 or binary file '{rel_path}'.",
            ToolErrorCode.BINARY_FILE,
        )

    effective_old = old_text
    effective_new = new_text
    match_count = original.count(effective_old)

    if match_count == 0 and "\r\n" in original and "\r\n" not in old_text:
        crlf_old = old_text.replace("\n", "\r\n")
        crlf_count = original.count(crlf_old)
        if crlf_count > 0:
            effective_old = crlf_old
            match_count = crlf_count

    if "\r\n" in original and "\r\n" not in effective_new and "\n" in effective_new:
        effective_new = effective_new.replace("\n", "\r\n")

    if match_count == 0:
        return _error_result(
            "edit_file",
            f"Target text not found in '{rel_path}'.",
            ToolErrorCode.EDIT_NOT_FOUND,
        )
    if match_count > 1 and not replace_all:
        return _error_result(
            "edit_file",
            (
                f"Target text matched {match_count} locations in '{rel_path}'; "
                "set replace_all=True or provide more context."
            ),
            ToolErrorCode.EDIT_AMBIGUOUS,
        )

    if effective_old == effective_new:
        return ToolResult(
            tool_name="edit_file",
            success=True,
            output=f"No changes made to '{rel_path}' (old_text equals new_text).",
            mutated_files=[],
            metadata={"path": rel_path, "replacements": 0, "no_op": True},
        )

    if replace_all:
        updated = original.replace(effective_old, effective_new)
        replacements = match_count
    else:
        updated = original.replace(effective_old, effective_new, 1)
        replacements = 1

    _atomic_write_bytes(resolved, updated.encode("utf-8"), prefix=".zymis_edit_")

    diff_lines = list(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            updated.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
        )
    )
    diff_text = "".join(diff_lines)
    if len(diff_text) > _MAX_DIFF_CHARS:
        diff_text = f"{diff_text[:_MAX_DIFF_CHARS]}\n... [diff truncated]"
    scrubbed_diff = (
        security.scrub_text(diff_text) or f"Updated '{rel_path}' ({replacements} replacement(s))."
    )

    return ToolResult(
        tool_name="edit_file",
        success=True,
        output=scrubbed_diff,
        mutated_files=[rel_path],
        metadata={
            "path": rel_path,
            "replacements": replacements,
            "lines_before": len(original.splitlines()),
            "lines_after": len(updated.splitlines()),
        },
    )


async def execute_write_file(
    security: WorkspaceSecurityPolicy,
    arguments: dict[str, Any],
    mode: ToolAccessMode,
) -> ToolResult:
    """Create or overwrite a file within the workspace atomically (SURGICAL mode only)."""
    if mode != ToolAccessMode.SURGICAL:
        return _error_result(
            "write_file",
            "write_file is only permitted in SURGICAL mode.",
            ToolErrorCode.PERMISSION_DENIED,
        )

    raw_path = arguments.get("path")
    content = arguments.get("content")
    overwrite = arguments.get("overwrite", True)

    if not isinstance(raw_path, str):
        return _error_result(
            "write_file", "Argument 'path' must be a string.", ToolErrorCode.INVALID_ARGUMENTS
        )
    if not isinstance(content, str):
        return _error_result(
            "write_file", "Argument 'content' must be a string.", ToolErrorCode.INVALID_ARGUMENTS
        )
    if not isinstance(overwrite, bool):
        return _error_result(
            "write_file",
            "Argument 'overwrite' must be a boolean.",
            ToolErrorCode.INVALID_ARGUMENTS,
        )

    resolved = security.resolve_path(raw_path, allow_root=False, check_secret=True, for_write=True)
    rel_path = security.relative_posix(resolved)

    if resolved.exists() and resolved.is_dir():
        return _error_result(
            "write_file", f"Path '{rel_path}' is a directory.", ToolErrorCode.IS_A_DIRECTORY
        )

    existed = resolved.exists()
    if existed and not overwrite:
        return _error_result(
            "write_file",
            f"File '{rel_path}' already exists and overwrite is False.",
            ToolErrorCode.PERMISSION_DENIED,
        )

    resolved.parent.mkdir(parents=True, exist_ok=True)
    encoded = content.encode("utf-8")
    _atomic_write_bytes(resolved, encoded, prefix=".zymis_write_")

    lines_written = len(content.splitlines())
    verb = "Overwrote" if existed else "Created"
    return ToolResult(
        tool_name="write_file",
        success=True,
        output=f"{verb} '{rel_path}' ({len(encoded)} bytes, {lines_written} lines).",
        mutated_files=[rel_path],
        metadata={
            "path": rel_path,
            "bytes_written": len(encoded),
            "lines_written": lines_written,
            "created": not existed,
        },
    )


def build_filesystem_specs(security: WorkspaceSecurityPolicy) -> list[ToolSpec]:
    """Construct ToolSpec definitions for read_file, edit_file, and write_file."""

    async def _read_handler(arguments: dict[str, Any], mode: ToolAccessMode) -> ToolResult:
        return await execute_read_file(security, arguments, mode)

    async def _edit_handler(arguments: dict[str, Any], mode: ToolAccessMode) -> ToolResult:
        return await execute_edit_file(security, arguments, mode)

    async def _write_handler(arguments: dict[str, Any], mode: ToolAccessMode) -> ToolResult:
        return await execute_write_file(security, arguments, mode)

    return [
        ToolSpec(
            name="read_file",
            description=(
                "Read a UTF-8 text file inside the workspace with optional 1-indexed inclusive "
                "line range and secret redaction."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative or workspace-internal file path.",
                    },
                    "start_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional 1-indexed inclusive start line.",
                    },
                    "end_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional 1-indexed inclusive end line.",
                    },
                    "max_bytes": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": _HARD_READ_MAX_BYTES,
                        "default": _DEFAULT_READ_MAX_BYTES,
                        "description": "Maximum UTF-8 bytes to return before truncation.",
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            allowed_modes=frozenset({ToolAccessMode.READ_ONLY, ToolAccessMode.SURGICAL}),
            is_mutating=False,
            handler=_read_handler,
        ),
        ToolSpec(
            name="edit_file",
            description=(
                "Edit an existing UTF-8 file in the workspace via exact text replacement "
                "(SURGICAL mode only)."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative or workspace-internal file path.",
                    },
                    "old_text": {
                        "type": "string",
                        "description": "Exact non-empty text block to replace.",
                    },
                    "new_text": {
                        "type": "string",
                        "description": "Replacement text block.",
                    },
                    "replace_all": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Replace all occurrences instead of requiring a unique match."
                        ),
                    },
                },
                "required": ["path", "old_text", "new_text"],
                "additionalProperties": False,
            },
            allowed_modes=frozenset({ToolAccessMode.SURGICAL}),
            is_mutating=True,
            handler=_edit_handler,
        ),
        ToolSpec(
            name="write_file",
            description=(
                "Create or overwrite a UTF-8 file inside the workspace atomically "
                "(SURGICAL mode only)."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative or workspace-internal file path.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Full UTF-8 text content to write.",
                    },
                    "overwrite": {
                        "type": "boolean",
                        "default": True,
                        "description": "Allow overwriting an existing file when True.",
                    },
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
            allowed_modes=frozenset({ToolAccessMode.SURGICAL}),
            is_mutating=True,
            handler=_write_handler,
        ),
    ]
