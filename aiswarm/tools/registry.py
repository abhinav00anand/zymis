"""Central registry and dispatcher for native repository agent tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aiswarm.security.audit import AuditLedger, EventType
from aiswarm.security.sandbox import ExecutionSandbox, SandboxViolationError
from aiswarm.tools.base import (
    TOOL_NAMES,
    ToolAccessMode,
    ToolErrorCode,
    ToolResult,
    ToolSpec,
)
from aiswarm.tools.code_intelligence import CodeIntelligenceTools
from aiswarm.tools.command import build_command_specs
from aiswarm.tools.filesystem import build_filesystem_specs
from aiswarm.tools.git_tools import GitSafetyTools
from aiswarm.tools.orchestration import OrchestrationTools
from aiswarm.tools.sandbox_multimodal import SandboxMultimodalTools
from aiswarm.tools.search import build_search_specs
from aiswarm.tools.security import ToolSecurityError, WorkspaceSecurityPolicy
from aiswarm.tools.unique_tools import UniqueAgentTools
from aiswarm.tools.web_browser import WebBrowserTools
from aiswarm.utils.compat_log import get_logger

logger = get_logger(__name__)

_SECURITY_ERROR_CODES: frozenset[str] = frozenset(
    {
        ToolErrorCode.PERMISSION_DENIED.value,
        ToolErrorCode.PATH_CONFINEMENT_ERROR.value,
        ToolErrorCode.SECRET_FILE_BLOCKED.value,
        ToolErrorCode.COMMAND_BLOCKED.value,
    }
)


class ToolRegistry:
    """Registry exposing OpenAI schemas and workspace-confined async execution for native tools."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        sandbox: ExecutionSandbox | None = None,
        security: WorkspaceSecurityPolicy | None = None,
        audit_ledger: AuditLedger | None = None,
        command_timeout: float = 60.0,
        max_output_bytes: int = 100_000,
        allow_network: bool = False,
        enable_audit: bool = True,
        allow_production_spawn: bool = False,
    ) -> None:
        resolved_root = Path(workspace_root).resolve()
        if security is not None:
            self.security = security
        else:
            effective_sandbox = sandbox or ExecutionSandbox(
                workspace_dir=resolved_root,
                timeout=command_timeout,
                max_output_bytes=max_output_bytes,
                allow_network=allow_network,
            )
            self.security = WorkspaceSecurityPolicy(
                workspace_root=resolved_root,
                sandbox=effective_sandbox,
                audit_ledger=audit_ledger,
                enable_audit=enable_audit,
            )

        self.sandbox: ExecutionSandbox = self.security.sandbox
        self.allow_production_spawn = allow_production_spawn
        self._tools: dict[str, ToolSpec] = {}

        # Specialized Tool Engines
        self.code_intel = CodeIntelligenceTools(
            workspace_root=resolved_root, security_policy=self.security
        )
        self.web_browser = WebBrowserTools()
        self.orchestration = OrchestrationTools(
            workspace_root=resolved_root, allow_production_spawn=self.allow_production_spawn
        )
        self.git_safety = GitSafetyTools(
            workspace_root=resolved_root, security_policy=self.security
        )
        self.sandbox_multimodal = SandboxMultimodalTools(
            workspace_root=resolved_root, security_policy=self.security
        )
        self.unique_tools = UniqueAgentTools(
            workspace_root=resolved_root, security_policy=self.security
        )

        self._register_default_tools()
        self._register_extended_tools()

    def _register_default_tools(self) -> None:
        fs_specs = {spec.name: spec for spec in build_filesystem_specs(self.security)}
        search_specs = {spec.name: spec for spec in build_search_specs(self.security)}
        cmd_specs = {spec.name: spec for spec in build_command_specs(self.security)}

        all_specs = {**fs_specs, **search_specs, **cmd_specs}
        for name in TOOL_NAMES:
            if name in all_specs:
                self._tools[name] = all_specs[name]

    def _register_extended_tools(self) -> None:
        """Registers rich modern agent tools for direct lane execution."""
        modes_all = (ToolAccessMode.READ_ONLY, ToolAccessMode.SURGICAL)
        modes_surgical = (ToolAccessMode.SURGICAL,)

        # 1. Code Intelligence
        self._register(
            name="codebase_search",
            description="Queries vector embeddings / semantic intent of repository files.",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
                "required": ["query"],
            },
            handler=lambda args: self.code_intel.codebase_search(
                args.get("query", ""), args.get("top_k", 5)
            ),
            allowed_modes=modes_all,
        )
        self._register(
            name="get_file_outline",
            description="Returns structural outline of classes, functions, and imports in a file.",
            parameters={
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"],
            },
            handler=lambda args: self.code_intel.get_file_outline(args.get("file_path", "")),
            allowed_modes=modes_all,
        )
        self._register(
            name="get_symbols",
            description="Extracts declared functions, classes, and symbols from a file.",
            parameters={
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"],
            },
            handler=lambda args: self.code_intel.get_symbols(args.get("file_path", "")),
            allowed_modes=modes_all,
        )
        self._register(
            name="go_to_definition",
            description="Locates where a function or class is defined across the workspace.",
            parameters={
                "type": "object",
                "properties": {"symbol_name": {"type": "string"}},
                "required": ["symbol_name"],
            },
            handler=lambda args: self.code_intel.go_to_definition(args.get("symbol_name", "")),
            allowed_modes=modes_all,
        )
        self._register(
            name="find_references",
            description="Finds references and call sites for a symbol across workspace files.",
            parameters={
                "type": "object",
                "properties": {"symbol_name": {"type": "string"}},
                "required": ["symbol_name"],
            },
            handler=lambda args: self.code_intel.find_references(args.get("symbol_name", "")),
            allowed_modes=modes_all,
        )
        self._register(
            name="read_lints",
            description="Reads real-time syntax errors and AST diagnostics without running full builds.",
            parameters={"type": "object", "properties": {"file_path": {"type": "string"}}},
            handler=lambda args: self.code_intel.read_lints(args.get("file_path")),
            allowed_modes=modes_all,
        )

        # 2. Browser & Web
        self._register(
            name="web_search",
            description="Searches live internet and documentation for APIs, errors, or libraries.",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
            handler=lambda args: self.web_browser.web_search(args.get("query", "")),
            allowed_modes=modes_all,
        )
        self._register(
            name="fetch_url",
            description="Fetches a web page or documentation URL and returns clean readable markdown/text.",
            parameters={
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
            handler=lambda args: self.web_browser.fetch_url(args.get("url", "")),
            allowed_modes=modes_all,
        )
        self._register(
            name="browser_navigate",
            description="Navigates headless browser to a local or remote URL.",
            parameters={
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
            handler=lambda args: self.web_browser.browser_navigate(args.get("url", "")),
            allowed_modes=modes_all,
        )
        self._register(
            name="browser_click",
            description="Clicks on a selector or UI element in browser view.",
            parameters={
                "type": "object",
                "properties": {"selector": {"type": "string"}},
                "required": ["selector"],
            },
            handler=lambda args: self.web_browser.browser_click(args.get("selector", "")),
            allowed_modes=modes_surgical,
        )
        self._register(
            name="browser_type",
            description="Types text into an input element in browser view.",
            parameters={
                "type": "object",
                "properties": {"selector": {"type": "string"}, "text": {"type": "string"}},
                "required": ["selector", "text"],
            },
            handler=lambda args: self.web_browser.browser_type(
                args.get("selector", ""), args.get("text", "")
            ),
            allowed_modes=modes_surgical,
        )
        self._register(
            name="browser_scroll",
            description="Scrolls viewport in headless browser.",
            parameters={
                "type": "object",
                "properties": {"direction": {"type": "string"}, "amount": {"type": "integer"}},
            },
            handler=lambda args: self.web_browser.browser_scroll(
                args.get("direction", "down"), args.get("amount", 500)
            ),
            allowed_modes=modes_all,
        )
        self._register(
            name="take_screenshot",
            description="Captures page screenshot for visual verification.",
            parameters={"type": "object", "properties": {"output_path": {"type": "string"}}},
            handler=lambda args: self.web_browser.take_screenshot(
                args.get("output_path", "screenshot.png")
            ),
            allowed_modes=modes_all,
        )
        self._register(
            name="read_console_logs",
            description="Reads browser console logs and JavaScript errors.",
            parameters={"type": "object", "properties": {}},
            handler=lambda _: self.web_browser.read_console_logs(),
            allowed_modes=modes_all,
        )
        self._register(
            name="inspect_network",
            description="Reads browser network requests and status codes.",
            parameters={"type": "object", "properties": {}},
            handler=lambda _: self.web_browser.inspect_network(),
            allowed_modes=modes_all,
        )

        # 3. Agent Orchestration, Memory & Delegation
        self._register(
            name="todo_write",
            description="Creates, updates, and checks off structured task implementation lists.",
            parameters={
                "type": "object",
                "properties": {"tasks": {"description": "List of task objects or string"}},
                "required": ["tasks"],
            },
            handler=lambda args: self.orchestration.todo_write(args.get("tasks", [])),
            allowed_modes=modes_all,
        )
        self._register(
            name="spawn_subagent",
            description="Spins up an isolated subagent for task delegation (authorized in --production mode).",
            parameters={
                "type": "object",
                "properties": {"role": {"type": "string"}, "instruction": {"type": "string"}},
                "required": ["role", "instruction"],
            },
            handler=lambda args: self.orchestration.spawn_subagent(
                args.get("role", ""), args.get("instruction", "")
            ),
            allowed_modes=modes_surgical,
        )
        self._register(
            name="update_memory",
            description="Stores persistent user preferences or architectural decisions across sessions.",
            parameters={
                "type": "object",
                "properties": {"key": {"type": "string"}, "value": {"type": "string"}},
                "required": ["key", "value"],
            },
            handler=lambda args: self.orchestration.update_memory(
                args.get("key", ""), args.get("value", "")
            ),
            allowed_modes=modes_all,
        )
        self._register(
            name="save_artifact",
            description="Saves a permanent walkthrough or specification artifact to .zymis/artifacts.",
            parameters={
                "type": "object",
                "properties": {"name": {"type": "string"}, "content": {"type": "string"}},
                "required": ["name", "content"],
            },
            handler=lambda args: self.orchestration.save_artifact(
                args.get("name", ""), args.get("content", "")
            ),
            allowed_modes=modes_surgical,
        )
        self._register(
            name="ask_user",
            description="Prompts human user with structured questions or approval requests.",
            parameters={
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "options": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["question"],
            },
            handler=lambda args: self.orchestration.ask_user(
                args.get("question", ""), args.get("options")
            ),
            allowed_modes=modes_all,
        )
        self._register(
            name="notebook_scratchpad",
            description="Transient key-value scratchpad memory for findings during long tasks.",
            parameters={
                "type": "object",
                "properties": {"key": {"type": "string"}, "value": {"type": "string"}},
                "required": ["key"],
            },
            handler=lambda args: self.orchestration.notebook_scratchpad(
                args.get("key", ""), args.get("value")
            ),
            allowed_modes=modes_all,
        )
        self._register(
            name="compress_context",
            description="Compacts past tool traces and frees up context window tokens.",
            parameters={
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
            },
            handler=lambda args: self.orchestration.compress_context(args.get("summary", "")),
            allowed_modes=modes_all,
        )

        # 4. Git, Safety & Processes
        self._register(
            name="git_status_and_diff",
            description="Returns concise git status and unstaged diff to review edits before finishing.",
            parameters={"type": "object", "properties": {}},
            handler=lambda _: self.git_safety.git_status_and_diff(),
            allowed_modes=modes_all,
        )
        self._register(
            name="git_blame",
            description="Inspects line-by-line commit blame on a file.",
            parameters={
                "type": "object",
                "properties": {"file_path": {"type": "string"}, "lines": {"type": "string"}},
                "required": ["file_path"],
            },
            handler=lambda args: self.git_safety.git_blame(
                args.get("file_path", ""), args.get("lines")
            ),
            allowed_modes=modes_all,
        )
        self._register(
            name="git_log_file",
            description="Returns recent commit history for a file.",
            parameters={
                "type": "object",
                "properties": {"file_path": {"type": "string"}, "max_count": {"type": "integer"}},
                "required": ["file_path"],
            },
            handler=lambda args: self.git_safety.git_log_file(
                args.get("file_path", ""), args.get("max_count", 5)
            ),
            allowed_modes=modes_all,
        )
        self._register(
            name="create_checkpoint",
            description="Creates a safe workspace snapshot/checkpoint before risky edits.",
            parameters={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
            handler=lambda args: self.git_safety.create_checkpoint(args.get("name", "")),
            allowed_modes=modes_surgical,
        )
        self._register(
            name="revert_to_checkpoint",
            description="Rolls back workspace state to a previously saved checkpoint.",
            parameters={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
            handler=lambda args: self.git_safety.revert_to_checkpoint(args.get("name", "")),
            allowed_modes=modes_surgical,
        )
        self._register(
            name="validate_syntax",
            description="Runs instant in-process syntax validation on an edited file.",
            parameters={
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"],
            },
            handler=lambda args: self.git_safety.validate_syntax(args.get("file_path", "")),
            allowed_modes=modes_all,
        )
        self._register(
            name="start_background_process",
            description="Starts long-running dev servers or watchers in the background.",
            parameters={
                "type": "object",
                "properties": {"command": {"type": "string"}, "name": {"type": "string"}},
                "required": ["command"],
            },
            handler=lambda args: self.git_safety.start_background_process(
                args.get("command", ""), args.get("name")
            ),
            allowed_modes=modes_surgical,
        )
        self._register(
            name="read_process_logs",
            description="Reads stdout/stderr log buffer from a running background server.",
            parameters={
                "type": "object",
                "properties": {"proc_id": {"type": "string"}},
                "required": ["proc_id"],
            },
            handler=lambda args: self.git_safety.read_process_logs(args.get("proc_id", "")),
            allowed_modes=modes_all,
        )
        self._register(
            name="kill_process",
            description="Cleanly terminates a running background process by id.",
            parameters={
                "type": "object",
                "properties": {"proc_id": {"type": "string"}},
                "required": ["proc_id"],
            },
            handler=lambda args: self.git_safety.kill_process(args.get("proc_id", "")),
            allowed_modes=modes_surgical,
        )

        # 5. Multimodal & Sandbox
        self._register(
            name="execute_python_sandbox",
            description="Executes a temporary Python script in an isolated directory without modifying workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "script_code": {"type": "string"},
                    "timeout_seconds": {"type": "integer"},
                },
                "required": ["script_code"],
            },
            handler=lambda args: self.sandbox_multimodal.execute_python_sandbox(
                args.get("script_code", ""), args.get("timeout_seconds", 15)
            ),
            allowed_modes=modes_all,
        )
        self._register(
            name="view_image",
            description="Loads local image or mockup into model vision context.",
            parameters={
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"],
            },
            handler=lambda args: self.sandbox_multimodal.view_image(args.get("file_path", "")),
            allowed_modes=modes_all,
        )

        # 6. Unique High-Leverage Developer Tools
        self._register(
            name="ast_refactor_rewrite",
            description="Structurally renames a function, class, or symbol in a Python file via AST with syntax verification.",
            parameters={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "target_name": {"type": "string"},
                    "new_name": {"type": "string"},
                    "node_type": {"type": "string", "enum": ["any", "function", "class"]},
                },
                "required": ["file_path", "target_name", "new_name"],
            },
            handler=lambda args: self.unique_tools.ast_refactor_rewrite(
                args.get("file_path", ""),
                args.get("target_name", ""),
                args.get("new_name", ""),
                args.get("node_type", "any"),
            ),
            allowed_modes=modes_surgical,
            is_mutating=True,
        )
        self._register(
            name="dependency_graph_analyzer",
            description="Analyzes workspace import edges and blast radius (source dependents + affected tests) for a file.",
            parameters={
                "type": "object",
                "properties": {"target_file": {"type": "string"}},
                "required": ["target_file"],
            },
            handler=lambda args: self.unique_tools.dependency_graph_analyzer(
                args.get("target_file", "")
            ),
            allowed_modes=modes_all,
        )
        self._tools["diff_patch_validator"] = ToolSpec(
            name="diff_patch_validator",
            description="Applies a unified diff in memory, validates AST/JSON syntax, and optionally writes to disk.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "unified_diff": {"type": "string"},
                    "apply": {"type": "boolean"},
                },
                "required": ["file_path", "unified_diff"],
            },
            allowed_modes=frozenset(modes_all),
            is_mutating=True,
            handler=lambda args, mode: self.unique_tools.diff_patch_validator(
                args.get("file_path", ""),
                args.get("unified_diff", ""),
                bool(args.get("apply", False)),
                mode=mode,
            ),
        )
        self._register(
            name="sqlite_semantic_vault",
            description="Persistent SQLite key-value and search scratchpad (.zymis/vault.db) across turns.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["set", "get", "search", "list", "delete"],
                    },
                    "key": {"type": "string"},
                    "value": {"type": "string"},
                    "query": {"type": "string"},
                    "namespace": {"type": "string"},
                },
                "required": ["action"],
            },
            handler=lambda args: self.unique_tools.sqlite_semantic_vault(
                args.get("action", ""),
                args.get("key"),
                args.get("value"),
                args.get("query"),
                args.get("namespace", "default"),
            ),
            allowed_modes=modes_all,
        )
        self._register(
            name="api_spec_introspection",
            description="Extracts FastAPI/APIRouter routes via AST and optionally probes a live HTTP endpoint.",
            parameters={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "base_url": {"type": "string"},
                    "test_endpoint": {"type": "string"},
                    "method": {"type": "string"},
                },
            },
            handler=lambda args: self.unique_tools.api_spec_introspection(
                args.get("file_path"),
                args.get("base_url"),
                args.get("test_endpoint"),
                args.get("method", "GET"),
            ),
            allowed_modes=modes_all,
        )

    def _register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: Any,
        allowed_modes: tuple[ToolAccessMode, ...],
        is_mutating: bool = False,
    ) -> None:
        async def _wrapped_handler(args: dict[str, Any], mode: ToolAccessMode) -> ToolResult:
            res = handler(args)
            if hasattr(res, "__await__"):
                return await res
            return res

        self._tools[name] = ToolSpec(
            name=name,
            description=description,
            parameters_schema=parameters,
            handler=_wrapped_handler,
            allowed_modes=frozenset(allowed_modes),
            is_mutating=is_mutating,
        )

    def list_tools(self, mode: ToolAccessMode | str = ToolAccessMode.SURGICAL) -> list[str]:
        """Return ordered tool names available for the given access mode."""
        normalized_mode = ToolAccessMode.normalize(mode)
        return [spec.name for spec in self._tools.values() if normalized_mode in spec.allowed_modes]

    def get_openai_schemas(
        self,
        mode: ToolAccessMode | str = ToolAccessMode.SURGICAL,
    ) -> list[dict[str, Any]]:
        """Return OpenAI-compatible function-calling schemas filtered by access mode."""
        normalized_mode = ToolAccessMode.normalize(mode)
        return [
            spec.to_openai_schema()
            for spec in self._tools.values()
            if normalized_mode in spec.allowed_modes
        ]

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any] | str | None = None,
        mode: ToolAccessMode | str = ToolAccessMode.SURGICAL,
    ) -> ToolResult:
        """Execute a registered tool safely and return a structured ToolResult."""
        try:
            normalized_mode = ToolAccessMode.normalize(mode)
        except ValueError as exc:
            return ToolResult(
                tool_name=name,
                success=False,
                output="",
                error=str(exc),
                metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
            )

        spec = self._tools.get(name)
        if spec is None:
            return ToolResult(
                tool_name=name,
                success=False,
                output="",
                error=f"Unknown tool '{name}'. Available tools: {list(self._tools.keys())}",
                metadata={"error_code": ToolErrorCode.UNKNOWN_TOOL.value},
            )

        if normalized_mode not in spec.allowed_modes:
            return ToolResult(
                tool_name=name,
                success=False,
                output="",
                error=(
                    f"Tool '{name}' is not permitted in {normalized_mode.value} mode. "
                    f"Allowed modes: {[m.value for m in spec.allowed_modes]}"
                ),
                metadata={"error_code": ToolErrorCode.PERMISSION_DENIED.value},
            )

        parsed_arguments: dict[str, Any] = {}
        if arguments is not None:
            if isinstance(arguments, str):
                try:
                    loaded = json.loads(arguments)
                    if not isinstance(loaded, dict):
                        return ToolResult(
                            tool_name=name,
                            success=False,
                            output="",
                            error="Tool arguments must decode to a JSON object/dict.",
                            metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
                        )
                    parsed_arguments = loaded
                except Exception as exc:
                    return ToolResult(
                        tool_name=name,
                        success=False,
                        output="",
                        error=f"Malformed JSON arguments: {exc}",
                        metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
                    )
            elif isinstance(arguments, dict):
                parsed_arguments = arguments
            else:
                return ToolResult(
                    tool_name=name,
                    success=False,
                    output="",
                    error="Tool arguments must be a dictionary or a valid JSON string.",
                    metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
                )

        try:
            result = await spec.handler(parsed_arguments, normalized_mode)
            if not isinstance(result, ToolResult):
                result = ToolResult(
                    tool_name=name,
                    success=True,
                    output=str(result),
                )
        except SandboxViolationError as exc:
            logger.warning("tool.sandbox_violation", tool=name, error=str(exc))
            result = ToolResult(
                tool_name=name,
                success=False,
                output="",
                error=str(exc),
                metadata={"error_code": ToolErrorCode.COMMAND_BLOCKED.value},
            )
        except ToolSecurityError as exc:
            logger.warning("tool.security_violation", tool=name, error=str(exc))
            err_code = getattr(exc, "error_code", None) or getattr(
                exc, "code", ToolErrorCode.PERMISSION_DENIED.value
            )
            result = ToolResult(
                tool_name=name,
                success=False,
                output="",
                error=str(exc),
                metadata={"error_code": err_code if isinstance(err_code, str) else err_code.value},
            )
        except Exception as exc:
            logger.exception("tool.unhandled_exception", tool=name, error=str(exc))
            result = ToolResult(
                tool_name=name,
                success=False,
                output="",
                error=f"Unhandled tool failure: {exc}",
                metadata={"error_code": ToolErrorCode.EXECUTION_FAILED.value},
            )

        if self.security.enable_audit:
            event_type = EventType.TOOL_SPAWN
            if not result.success and (result.metadata.get("error_code") in _SECURITY_ERROR_CODES):
                event_type = EventType.POLICY_VIOLATION

            await self.security.record_audit(
                event_type=event_type,
                action=f"tool_execution:{name}",
                outcome="success" if result.success else "failure",
                metadata={
                    "tool": name,
                    "mode": normalized_mode.value,
                    "success": result.success,
                    "error": result.error,
                    "mutated_files": result.mutated_files,
                },
            )

        return result
