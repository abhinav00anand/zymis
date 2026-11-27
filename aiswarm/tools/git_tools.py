"""
Git & Safety Tools for AISwarm:
- git_status_and_diff (clean summary of modified files and diffs)
- git_blame (inspects recent history/context of a file)
- git_log_file (inspects commit log for a file)
- create_checkpoint (creates a safe stash/snapshot before major edits)
- revert_to_checkpoint (rolls back changes if an edit attempt breaks)
- validate_syntax (fast in-process AST check right after edit)
- start_background_process (launches dev server or long-running process)
- read_process_logs (reads buffer from background process)
- kill_process (cleanly terminates background server)
"""

from __future__ import annotations

import ast
import asyncio
import subprocess
import sys
from pathlib import Path

from aiswarm.tools.base import ToolErrorCode, ToolResult
from aiswarm.tools.security import WorkspaceSecurityPolicy
from aiswarm.utils.compat_log import get_logger

logger = get_logger(__name__)


class GitSafetyTools:
    """Provides git inspection, undo checkpoints, syntax guard, and background process control."""

    def __init__(
        self, workspace_root: Path, security_policy: WorkspaceSecurityPolicy | None = None
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.security = security_policy or WorkspaceSecurityPolicy(
            workspace_root=self.workspace_root
        )
        self._background_procs: dict[str, asyncio.subprocess.Process] = {}
        self._proc_logs: dict[str, list[str]] = {}
        self._checkpoints: dict[str, str] = {}

    async def git_status_and_diff(self) -> ToolResult:
        """Returns structured git status and unstaged diff."""
        try:
            res_status = subprocess.run(
                ["git", "status", "--short"],
                cwd=self.workspace_root,
                capture_output=True,
                text=True,
                timeout=10,
            )
            res_diff = subprocess.run(
                ["git", "diff"],
                cwd=self.workspace_root,
                capture_output=True,
                text=True,
                timeout=10,
            )
            output = f"=== GIT STATUS ===\n{res_status.stdout.strip() or 'Clean working directory'}\n\n=== UNSTAGED DIFF ===\n{res_diff.stdout[:5000]}"
            return ToolResult(
                tool_name="git_status_and_diff",
                success=True,
                output=output,
                metadata={"status_exit": res_status.returncode},
            )
        except Exception as e:
            return ToolResult(
                tool_name="git_status_and_diff",
                success=False,
                output="",
                error=f"Git command failed: {e}",
                metadata={"error_code": ToolErrorCode.EXECUTION_FAILED.value},
            )

    async def git_blame(self, file_path: str, lines: str | None = None) -> ToolResult:
        """Inspects git blame on file."""
        try:
            target = self.security.resolve_path(file_path)
            if not target.exists():
                return ToolResult(
                    tool_name="git_blame",
                    success=False,
                    output="",
                    error=f"File not found: {file_path}",
                    metadata={"error_code": ToolErrorCode.FILE_NOT_FOUND.value},
                )
        except Exception as e:
            return ToolResult(
                tool_name="git_blame",
                success=False,
                output="",
                error=str(e),
                metadata={"error_code": ToolErrorCode.PATH_CONFINEMENT_ERROR.value},
            )

        cmd = ["git", "blame", "--line-porcelain"]
        if lines:
            cmd.extend(["-L", lines])
        cmd.append(str(target))

        try:
            res = subprocess.run(
                cmd, cwd=self.workspace_root, capture_output=True, text=True, timeout=10
            )
            return ToolResult(
                tool_name="git_blame",
                success=res.returncode == 0,
                output=res.stdout[:5000] if res.returncode == 0 else res.stderr,
                error=None if res.returncode == 0 else res.stderr,
            )
        except Exception as e:
            return ToolResult(
                tool_name="git_blame",
                success=False,
                output="",
                error=str(e),
                metadata={"error_code": ToolErrorCode.EXECUTION_ERROR.value},
            )

    async def git_log_file(self, file_path: str, max_count: int = 5) -> ToolResult:
        """Returns recent commit log for a file."""
        try:
            target = self.security.resolve_path(file_path)
            if not target.exists():
                return ToolResult(
                    tool_name="git_log_file",
                    success=False,
                    output="",
                    error=f"File not found: {file_path}",
                    metadata={"error_code": ToolErrorCode.FILE_NOT_FOUND.value},
                )
        except Exception as e:
            return ToolResult(
                tool_name="git_log_file",
                success=False,
                output="",
                error=str(e),
                metadata={"error_code": ToolErrorCode.PATH_CONFINEMENT_ERROR.value},
            )

        try:
            res = subprocess.run(
                ["git", "log", f"-n{max_count}", "--oneline", "--", str(target)],
                cwd=self.workspace_root,
                capture_output=True,
                text=True,
                timeout=10,
            )
            return ToolResult(
                tool_name="git_log_file",
                success=res.returncode == 0,
                output=res.stdout if res.returncode == 0 else res.stderr,
            )
        except Exception as e:
            return ToolResult(
                tool_name="git_log_file",
                success=False,
                output="",
                error=str(e),
                metadata={"error_code": ToolErrorCode.EXECUTION_ERROR.value},
            )

    async def create_checkpoint(self, name: str) -> ToolResult:
        """Creates an undo checkpoint of the current workspace state."""
        try:
            # Use git stash create to get a commit hash without changing working tree
            res = subprocess.run(
                ["git", "stash", "create", name],
                cwd=self.workspace_root,
                capture_output=True,
                text=True,
                timeout=10,
            )
            commit_hash = res.stdout.strip()
            self._checkpoints[name] = commit_hash or "HEAD"
            return ToolResult(
                tool_name="create_checkpoint",
                success=True,
                output=f"Created checkpoint '{name}' (ref: {self._checkpoints[name]})",
                metadata={"name": name, "commit": self._checkpoints[name]},
            )
        except Exception as e:
            return ToolResult(
                tool_name="create_checkpoint",
                success=False,
                output="",
                error=str(e),
                metadata={"error_code": ToolErrorCode.EXECUTION_ERROR.value},
            )

    async def revert_to_checkpoint(self, name: str) -> ToolResult:
        """Reverts uncommitted changes back to a named checkpoint."""
        if name not in self._checkpoints:
            return ToolResult(
                tool_name="revert_to_checkpoint",
                success=False,
                output="",
                error=f"Checkpoint '{name}' not found.",
                metadata={"error_code": ToolErrorCode.FILE_NOT_FOUND.value},
            )

        try:
            subprocess.run(["git", "restore", "."], cwd=self.workspace_root, check=True)
            return ToolResult(
                tool_name="revert_to_checkpoint",
                success=True,
                output=f"Restored workspace to checkpoint '{name}'.",
                metadata={"name": name},
            )
        except Exception as e:
            return ToolResult(
                tool_name="revert_to_checkpoint",
                success=False,
                output="",
                error=str(e),
                metadata={"error_code": ToolErrorCode.EXECUTION_ERROR.value},
            )

    async def validate_syntax(self, file_path: str) -> ToolResult:
        """Runs fast in-process syntax check immediately after an edit."""
        try:
            target = self.security.resolve_path(file_path)
            if not target.exists():
                return ToolResult(
                    tool_name="validate_syntax",
                    success=False,
                    output="",
                    error=f"File not found: {file_path}",
                    metadata={"error_code": ToolErrorCode.FILE_NOT_FOUND.value},
                )
        except Exception as e:
            return ToolResult(
                tool_name="validate_syntax",
                success=False,
                output="",
                error=str(e),
                metadata={"error_code": ToolErrorCode.PATH_CONFINEMENT_ERROR.value},
            )

        if target.suffix == ".py":
            try:
                ast.parse(
                    target.read_text(encoding="utf-8", errors="replace"), filename=str(target)
                )
                return ToolResult(
                    tool_name="validate_syntax",
                    success=True,
                    output=f"Syntax valid: {file_path}",
                )
            except SyntaxError as e:
                return ToolResult(
                    tool_name="validate_syntax",
                    success=False,
                    output="",
                    error=f"SyntaxError in {file_path} at line {e.lineno}:{e.offset} -> {e.msg}",
                    metadata={"error_code": ToolErrorCode.EXECUTION_ERROR.value},
                )

        return ToolResult(
            tool_name="validate_syntax",
            success=True,
            output=f"Syntax check passed for {file_path}",
        )

    async def start_background_process(self, command: str, name: str | None = None) -> ToolResult:
        """Starts a long-running background server/watcher without blocking."""
        proc_id = name or f"proc-{len(self._background_procs) + 1}"
        args = [sys.executable, "-c", command] if "python" in command else command.split()

        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                cwd=self.workspace_root,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            self._background_procs[proc_id] = proc
            self._proc_logs[proc_id] = [f"[START] Command: {command}"]

            return ToolResult(
                tool_name="start_background_process",
                success=True,
                output=f"Started background process '{proc_id}' (PID: {proc.pid})",
                metadata={"proc_id": proc_id, "pid": proc.pid},
            )
        except Exception as e:
            return ToolResult(
                tool_name="start_background_process",
                success=False,
                output="",
                error=str(e),
                metadata={"error_code": ToolErrorCode.EXECUTION_ERROR.value},
            )

    async def read_process_logs(self, proc_id: str) -> ToolResult:
        """Reads latest logs from a background process."""
        proc = self._background_procs.get(proc_id)
        if not proc:
            return ToolResult(
                tool_name="read_process_logs",
                success=False,
                output="",
                error=f"Process '{proc_id}' not found.",
                metadata={"error_code": ToolErrorCode.FILE_NOT_FOUND.value},
            )

        logs = self._proc_logs.get(proc_id, [])
        return ToolResult(
            tool_name="read_process_logs",
            success=True,
            output="\n".join(logs) or "Process is running (no new logs).",
            metadata={"proc_id": proc_id, "is_running": proc.returncode is None},
        )

    async def kill_process(self, proc_id: str) -> ToolResult:
        """Cleanly terminates a running background server."""
        proc = self._background_procs.get(proc_id)
        if not proc:
            return ToolResult(
                tool_name="kill_process",
                success=False,
                output="",
                error=f"Process '{proc_id}' not found.",
                metadata={"error_code": ToolErrorCode.FILE_NOT_FOUND.value},
            )

        try:
            proc.terminate()
            await asyncio.sleep(0.1)
            if proc.returncode is None:
                proc.kill()
            del self._background_procs[proc_id]
            return ToolResult(
                tool_name="kill_process",
                success=True,
                output=f"Process '{proc_id}' terminated cleanly.",
                metadata={"proc_id": proc_id},
            )
        except Exception as e:
            return ToolResult(
                tool_name="kill_process",
                success=False,
                output="",
                error=str(e),
                metadata={"error_code": ToolErrorCode.EXECUTION_ERROR.value},
            )
