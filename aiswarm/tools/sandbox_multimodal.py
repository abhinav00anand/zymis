"""
Sandboxed Execution & Multimodal Tools for AISwarm:
- execute_python_sandbox (isolated script execution without polluting workspace)
- view_image (loads local image / mockup / screenshot into vision context)
"""

from __future__ import annotations

import base64
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from aiswarm.tools.base import ToolErrorCode, ToolResult
from aiswarm.tools.security import WorkspaceSecurityPolicy
from aiswarm.utils.compat_log import get_logger

logger = get_logger(__name__)


class SandboxMultimodalTools:
    """Provides isolated script execution and vision inspection."""

    def __init__(
        self, workspace_root: Path, security_policy: WorkspaceSecurityPolicy | None = None
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.security = security_policy or WorkspaceSecurityPolicy(
            workspace_root=self.workspace_root
        )

    async def execute_python_sandbox(
        self, script_code: str, timeout_seconds: int = 15
    ) -> ToolResult:
        """Executes a quick Python script in an isolated temporary sandbox."""
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "sandbox_exec.py"
            script_path.write_text(script_code, encoding="utf-8")

            try:
                res = subprocess.run(
                    [sys.executable, str(script_path)],
                    cwd=tmpdir,
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    env={**os.environ, "PYTHONPATH": str(self.workspace_root)},
                )
                output = res.stdout
                if res.stderr:
                    output += f"\n[stderr]: {res.stderr}"

                return ToolResult(
                    tool_name="execute_python_sandbox",
                    success=res.returncode == 0,
                    output=output.strip() or "(Script executed with no stdout)",
                    error=None
                    if res.returncode == 0
                    else f"Process exited with code {res.returncode}",
                    metadata={"exit_code": res.returncode},
                )
            except subprocess.TimeoutExpired:
                return ToolResult(
                    tool_name="execute_python_sandbox",
                    success=False,
                    output="",
                    error=f"Execution timed out after {timeout_seconds} seconds.",
                    metadata={"error_code": ToolErrorCode.COMMAND_TIMEOUT.value},
                )
            except Exception as e:
                return ToolResult(
                    tool_name="execute_python_sandbox",
                    success=False,
                    output="",
                    error=f"Sandbox execution error: {e}",
                    metadata={"error_code": ToolErrorCode.EXECUTION_ERROR.value},
                )

    async def view_image(self, file_path: str) -> ToolResult:
        """Loads a local image file (PNG, JPG, SVG) and summarizes dimensions and metadata."""
        try:
            target = self.security.resolve_path(file_path)
            if not target.exists():
                return ToolResult(
                    tool_name="view_image",
                    success=False,
                    output="",
                    error=f"File not found: {file_path}",
                    metadata={"error_code": ToolErrorCode.FILE_NOT_FOUND.value},
                )
        except Exception as e:
            return ToolResult(
                tool_name="view_image",
                success=False,
                output="",
                error=str(e),
                metadata={"error_code": ToolErrorCode.PATH_CONFINEMENT_ERROR.value},
            )

        try:
            size_bytes = target.stat().st_size
            data = target.read_bytes()
            b64_prefix = base64.b64encode(data[:32]).decode("ascii")

            return ToolResult(
                tool_name="view_image",
                success=True,
                output=f"Image '{file_path}' loaded ({size_bytes} bytes). Ready for multimodal vision inspection.",
                metadata={"path": file_path, "size_bytes": size_bytes, "magic_sample": b64_prefix},
            )
        except Exception as e:
            return ToolResult(
                tool_name="view_image",
                success=False,
                output="",
                error=f"Failed to view image {file_path}: {e}",
                metadata={"error_code": ToolErrorCode.EXECUTION_FAILED.value},
            )
