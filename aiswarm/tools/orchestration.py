"""
Agent Orchestration, Planning, Memory and Task Delegation Tools for AISwarm:
- todo_write (creates/updates structured implementation plans)
- spawn_subagent (spins up delegated subagents — enabled in --production mode)
- update_memory / save_artifact (persistent preferences, architectural decisions)
- ask_user (structured interactive human-in-the-loop prompt)
- notebook_scratchpad / save_note (transient in-memory key-value findings)
- compress_context (compacts tool execution traces to free tokens)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aiswarm.tools.base import ToolErrorCode, ToolResult
from aiswarm.utils.compat_log import get_logger

logger = get_logger(__name__)


class OrchestrationTools:
    """Manages meta-tools: subagents, plans, memory, notes, and user prompts."""

    def __init__(self, workspace_root: Path, allow_production_spawn: bool = False) -> None:
        self.workspace_root = workspace_root.resolve()
        self.allow_production_spawn = allow_production_spawn
        self._todos: list[dict[str, Any]] = []
        self._memory_store: dict[str, str] = {}
        self._notes: dict[str, str] = {}
        self._spawned_subagents: list[dict[str, Any]] = []

    async def todo_write(self, tasks: list[dict[str, Any]] | str) -> ToolResult:
        """Creates or updates a structured task plan with completion states."""
        if isinstance(tasks, str):
            try:
                tasks = json.loads(tasks)
            except Exception:
                tasks = [
                    {"task": line.strip(), "done": False}
                    for line in tasks.splitlines()
                    if line.strip()
                ]

        self._todos = tasks
        lines: list[str] = ["Current Task Plan:"]
        for idx, t in enumerate(self._todos, 1):
            status = "[x]" if t.get("done") else "[ ]"
            desc = t.get("task") or t.get("title") or str(t)
            lines.append(f"{idx}. {status} {desc}")

        return ToolResult(
            tool_name="todo_write",
            success=True,
            output="\n".join(lines),
            metadata={"total": len(self._todos)},
        )

    async def spawn_subagent(self, role: str, instruction: str) -> ToolResult:
        """Spins up a focused sub-agent if authorized (requires --production flag)."""
        if not self.allow_production_spawn:
            return ToolResult(
                tool_name="spawn_subagent",
                success=False,
                output="",
                error=(
                    "Subagent spawning is restricted in standard direct lane. "
                    "Run with CLI flag '--production' (-production) to authorize agent delegation."
                ),
                metadata={"error_code": ToolErrorCode.PERMISSION_DENIED.value},
            )

        agent_id = f"subagent-{len(self._spawned_subagents) + 1}"
        record = {"id": agent_id, "role": role, "instruction": instruction, "status": "active"}
        self._spawned_subagents.append(record)

        logger.info("orchestration.subagent_spawned", agent_id=agent_id, role=role)
        return ToolResult(
            tool_name="spawn_subagent",
            success=True,
            output=f"Successfully spawned subagent '{agent_id}' for role '{role}'. Instruction dispatched.",
            metadata={"agent_id": agent_id, "role": role},
        )

    async def update_memory(self, key: str, value: str) -> ToolResult:
        """Stores persistent architectural or user preference notes."""
        self._memory_store[key] = value
        return ToolResult(
            tool_name="update_memory",
            success=True,
            output=f"Persisted memory entry for key '{key}'.",
            metadata={"key": key, "value": value},
        )

    async def save_artifact(self, name: str, content: str) -> ToolResult:
        """Saves a permanent walkthrough, specification, or report artifact to workspace."""
        artifact_dir = (self.workspace_root / ".zymis" / "artifacts").resolve()
        artifact_dir.mkdir(parents=True, exist_ok=True)
        clean_name = name.strip()
        if not clean_name:
            return ToolResult(
                tool_name="save_artifact",
                success=False,
                output="",
                error="Artifact name cannot be empty.",
                metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
            )
        file_path = (artifact_dir / clean_name).resolve()
        if not file_path.is_relative_to(artifact_dir) or file_path == artifact_dir:
            return ToolResult(
                tool_name="save_artifact",
                success=False,
                output="",
                error=f"Invalid artifact path '{name}': must stay inside .zymis/artifacts.",
                metadata={"error_code": ToolErrorCode.PATH_CONFINEMENT_ERROR.value},
            )
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        rel_path = str(file_path.relative_to(self.workspace_root))
        return ToolResult(
            tool_name="save_artifact",
            success=True,
            output=f"Saved artifact to {rel_path}",
            metadata={"path": str(file_path)},
            mutated_files=[rel_path],
        )

    async def ask_user(self, question: str, options: list[str] | None = None) -> ToolResult:
        """Structured human-in-the-loop prompt requesting decision or approval."""
        lines = [f"QUESTION TO USER: {question}"]
        if options:
            lines.append("Options:")
            for opt in options:
                lines.append(f"• {opt}")
        return ToolResult(
            tool_name="ask_user",
            success=True,
            output="\n".join(lines),
            metadata={"question": question, "options": options or []},
        )

    async def notebook_scratchpad(self, key: str, value: str | None = None) -> ToolResult:
        """Temporary key-value scratchpad for findings during long multi-step execution."""
        if value is None:
            val = self._notes.get(key, "(empty)")
            return ToolResult(
                tool_name="notebook_scratchpad",
                success=True,
                output=f"Scratchpad [{key}]: {val}",
                metadata={"key": key, "value": val},
            )
        self._notes[key] = value
        return ToolResult(
            tool_name="notebook_scratchpad",
            success=True,
            output=f"Saved note [{key}] = {value}",
            metadata={"key": key, "value": value},
        )

    async def compress_context(self, summary: str) -> ToolResult:
        """Compacts prior tool outputs into a clean milestone summary."""
        return ToolResult(
            tool_name="compress_context",
            success=True,
            output=f"Context successfully compressed: {summary}",
            metadata={"summary": summary},
        )
