"""Base types, schemas, and mode contracts for native repository agent tools."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

TOOL_NAMES: tuple[str, ...] = (
    "read_file",
    "edit_file",
    "write_file",
    "run_command",
    "file_search",
    "grep_search",
)


class ToolAccessMode(StrEnum):
    """Execution access scope governing which tools and commands are permitted."""

    READ_ONLY = "READ_ONLY"
    SURGICAL = "SURGICAL"

    @classmethod
    def normalize(cls, value: str | ToolAccessMode) -> ToolAccessMode:
        """Normalize mode names and execution aliases into a canonical ToolAccessMode."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ValueError(f"Unsupported ToolAccessMode: {value!r}")

        normalized = value.strip().lower().replace("-", "_")
        if normalized in {"read_only", "readonly", "inspection", "study"}:
            return cls.READ_ONLY
        if normalized in {"surgical", "full", "single_agent"}:
            return cls.SURGICAL
        raise ValueError(f"Unsupported ToolAccessMode: {value!r}")


class ToolErrorCode(StrEnum):
    """Structured error codes attached to failed ToolResult metadata."""

    UNKNOWN_TOOL = "unknown_tool"
    PERMISSION_DENIED = "permission_denied"
    INVALID_ARGUMENTS = "invalid_arguments"
    PATH_CONFINEMENT_ERROR = "path_confinement_error"
    SECRET_FILE_BLOCKED = "secret_file_blocked"  # noqa: S105
    FILE_NOT_FOUND = "file_not_found"
    IS_A_DIRECTORY = "is_a_directory"
    BINARY_FILE = "binary_file"
    EDIT_NOT_FOUND = "edit_not_found"
    EDIT_AMBIGUOUS = "edit_ambiguous"
    COMMAND_BLOCKED = "command_blocked"
    COMMAND_TIMEOUT = "command_timeout"
    EXECUTION_ERROR = "execution_error"
    NOT_FOUND = "not_found"
    EXECUTION_FAILED = "execution_failed"
    TIMEOUT = "timeout"


@dataclass
class ToolResult:
    """Structured outcome returned by every native tool invocation."""

    tool_name: str
    success: bool
    output: str
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    mutated_files: list[str] = field(default_factory=list)
    is_verification: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize the result into a JSON-compatible dictionary."""
        return {
            "tool_name": self.tool_name,
            "success": self.success,
            "output": self.output,
            "error": self.error,
            "metadata": dict(self.metadata),
            "mutated_files": list(self.mutated_files),
            "is_verification": self.is_verification,
        }

    def to_message_content(self) -> str:
        """Format the result as JSON content for an LLM tool-response message."""
        return json.dumps(self.to_dict(), ensure_ascii=False)


ToolHandler = Callable[[dict[str, Any], ToolAccessMode], Awaitable[ToolResult]]


@dataclass(frozen=True)
class ToolSpec:
    """Definition, OpenAI parameter schema, mode policy, and handler for a tool."""

    name: str
    description: str
    parameters_schema: dict[str, Any]
    allowed_modes: frozenset[ToolAccessMode]
    is_mutating: bool
    handler: ToolHandler

    def to_openai_schema(self) -> dict[str, Any]:
        """Return the OpenAI-compatible function-calling tool schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }
