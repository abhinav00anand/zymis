"""
Capability Registry Subsystem — Dynamic Tool, Worker, and Sub-Agent Management.

Provides capability lookup, registration, and safe execution through sandboxing and governance policies.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from aiswarm.schemas.capabilities import CapabilityHandle, CapabilityRequest
from aiswarm.security.sandbox import ExecutionSandbox
from aiswarm.tools import TOOL_NAMES, ToolAccessMode, ToolRegistry
from aiswarm.utils.compat_log import get_logger

logger = get_logger(__name__)


class CapabilityRegistry:
    """Registry maintaining available tools, CLI adapters, workers, and helper agents."""

    def __init__(
        self,
        sandbox: ExecutionSandbox | None = None,
        workspace_root: str | Path | None = None,
        tool_registry: ToolRegistry | None = None,
    ) -> None:
        self.sandbox = sandbox or ExecutionSandbox(workspace_dir=workspace_root)
        effective_root = workspace_root or self.sandbox.workspace_dir
        self.tool_registry = tool_registry or ToolRegistry(
            workspace_root=effective_root,
            sandbox=self.sandbox,
        )
        self._handlers: dict[str, Callable[[dict[str, Any]], Any]] = {}
        self._register_default_capabilities()

    def _register_default_capabilities(self) -> None:
        """Register built-in CLI tool and code execution capabilities."""
        self.register("pytest", self._handle_pytest)
        self.register("ruff", self._handle_ruff)
        self.register("git", self._handle_git)
        self.register("python_exec", self._handle_python_exec)
        self.register("lightweight_execution", self._handle_lightweight_execution)
        self.register("cpp_compile", self._handle_cpp_compile)
        self.register("cpp_test", self._handle_cpp_test)
        self.register("custom_test", self._handle_custom_test)

        for tool_name in TOOL_NAMES:
            self.register(tool_name, self._make_native_tool_handler(tool_name))

    def _make_native_tool_handler(self, tool_name: str) -> Callable[[dict[str, Any]], Any]:
        async def _handler(params: dict[str, Any]) -> dict[str, Any]:
            tool_params = dict(params)
            raw_mode = tool_params.pop("mode", ToolAccessMode.READ_ONLY)
            result = await self.tool_registry.execute(tool_name, tool_params, mode=raw_mode)
            return result.to_dict()

        return _handler

    def has_capability(self, name: str) -> bool:
        """Return True if a capability handler is registered."""
        return name.lower() in self._handlers

    def list_capabilities(self) -> list[str]:
        """Return sorted list of registered capability names."""
        return sorted(self._handlers)

    def register(self, name: str, handler: Callable[[dict[str, Any]], Any]) -> None:
        """Register a new capability handler."""
        self._handlers[name.lower()] = handler
        logger.info("capability_registry.registered", name=name)

    async def invoke(self, request: CapabilityRequest) -> CapabilityHandle:
        """Invoke a capability by request and return a structured CapabilityHandle."""
        cap_name = request.capability_name.lower()
        if cap_name not in self._handlers:
            logger.error("capability_registry.unknown_capability", name=cap_name)
            return CapabilityHandle(
                request_id=request.request_id,
                capability_name=request.capability_name,
                status="FAILED",
                output=f"Capability '{request.capability_name}' is not registered in capability registry.",
            )

        try:
            logger.info(
                "capability_registry.invoke_start", name=cap_name, request_id=request.request_id
            )
            handler = self._handlers[cap_name]

            # Execute handler (supports both async and sync handlers)
            if inspect.iscoroutinefunction(handler):
                result = await handler(request.parameters)
            else:
                result = handler(request.parameters)

            status = "SUCCESS"
            exec_time = 0.0
            if isinstance(result, dict):
                exec_time = result.get("duration_seconds", 0.0)
                if "returncode" in result and result["returncode"] != 0:
                    status = "FAILED"
                elif "exit_code" in result and result["exit_code"] != 0:
                    status = "FAILED"
                elif result.get("success") is False or result.get("status") in ["FAILED", "ERROR"]:
                    status = "FAILED"
            elif result is False or result is None:
                status = "FAILED"

            return CapabilityHandle(
                request_id=request.request_id,
                capability_name=request.capability_name,
                status=status,
                output=result,
                execution_time_seconds=exec_time,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("capability_registry.invoke_error", name=cap_name, error=str(exc))
            return CapabilityHandle(
                request_id=request.request_id,
                capability_name=request.capability_name,
                status="FAILED",
                output=str(exc),
            )

    # Built-in capability handlers running via ExecutionSandbox
    async def _handle_pytest(self, params: dict[str, Any]) -> dict[str, Any]:
        import sys

        test_path = params.get("path", ".")
        test_cmd = params.get("test_command")
        if test_cmd and isinstance(test_cmd, list):
            return await self.sandbox.execute_sandboxed_command(test_cmd)
        elif test_cmd and isinstance(test_cmd, str):
            return await self.sandbox.execute_sandboxed_command([test_cmd, str(test_path)])
        return await self.sandbox.execute_sandboxed_command(
            [sys.executable, "-m", "pytest", str(test_path)]
        )

    async def _handle_ruff(self, params: dict[str, Any]) -> dict[str, Any]:
        import sys

        target_path = params.get("path", ".")
        return await self.sandbox.execute_sandboxed_command(
            [sys.executable, "-m", "ruff", "check", str(target_path)]
        )

    async def _handle_git(self, params: dict[str, Any]) -> dict[str, Any]:
        subcmd = params.get("subcommand", "status")
        return await self.sandbox.execute_sandboxed_command(["git", subcmd])

    async def _handle_python_exec(self, params: dict[str, Any]) -> dict[str, Any]:
        import sys

        script_path = params.get("script", "main.py")
        return await self.sandbox.execute_sandboxed_command([sys.executable, str(script_path)])

    async def _handle_lightweight_execution(self, params: dict[str, Any]) -> dict[str, Any]:
        import sys

        instruction = params.get("instruction", "echo 'lightweight_ok'")
        code = params.get("code")
        if code:
            return await self.sandbox.execute_sandboxed_command([sys.executable, "-c", code])
        return await self.sandbox.execute_sandboxed_command(
            [sys.executable, "-c", f"print({instruction!r})"]
        )

    async def _handle_cpp_compile(self, params: dict[str, Any]) -> dict[str, Any]:
        from aiswarm.compiler.cpp import CppCompiler

        compiler = CppCompiler(sandbox=self.sandbox)
        source_files = params.get("source_files") or [params.get("path", "main.cpp")]
        out_bin = params.get("output_binary", "main.exe")
        return cast(
            "dict[str, Any]",
            await compiler.compile(source_files=source_files, output_binary=out_bin),
        )

    async def _handle_cpp_test(self, params: dict[str, Any]) -> dict[str, Any]:
        from aiswarm.compiler.cpp import CppCompiler

        compiler = CppCompiler(sandbox=self.sandbox)
        out_bin = params.get("output_binary", "main.exe")
        return cast(
            "dict[str, Any]",
            await compiler.run_tests(test_binary=out_bin),
        )

    async def _handle_custom_test(self, params: dict[str, Any]) -> dict[str, Any]:
        test_cmd = params.get("test_command") or params.get("command") or ["pytest"]
        if isinstance(test_cmd, str):
            test_cmd = test_cmd.split()
        return await self.sandbox.execute_sandboxed_command(test_cmd)
