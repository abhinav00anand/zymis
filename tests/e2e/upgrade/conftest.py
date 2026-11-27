"""
Shared E2E Fixtures and Helpers for the Zymis Upgrade Test Suite (F1-F11).

Reuses `tests/e2e/conftest.py` fixtures (`isolated_env`, `isolated_checkpoints`,
`cli_runner`, `repo_workspace`, `task_factory`) via pytest dependency injection
without modifying or shadowing any existing fixture.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import shutil
import subprocess
import uuid
from collections import deque
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from typer.testing import CliRunner

import aiswarm.llm.adapter as adapter_mod
import aiswarm.security.audit as audit_mod
from aiswarm.llm.adapter import BaseLLMAdapter, LLMMessage, LLMResponse
from aiswarm.llm.viento import VientoAdapter
from aiswarm.security.auth import _SUPPORTED_KEY_ENVS

_UNSET = object()

_EXTRA_ENV_VARS_TO_CLEAR: tuple[str, ...] = (
    "OPENAI_API_BASE",
    "OPENAI_API_ADAPTER_URL",
    "VIENTO_API_URL",
    "VIENTO_BASE_URL",
    "VIENTO_SELECTED_MODEL",
    "ZYMIS_PREFERRED_PROVIDER",
    "ZYMIS_NOTEBOOK_MODE",
    "ZYMIS_ALLOW_OFFLINE",
    "ZYMIS_LOCAL_MODE",
    "ZYMIS_DEFERRED_INIT",
    "ZYMIS_ALLOW_ANONYMOUS",
)


# ── Offline Environment & Audit Isolation ─────────────────────────────────────


@pytest.fixture
def offline_upgrade_env(
    isolated_env: dict[str, str],
    isolated_checkpoints: Path,
    tmp_path: Path,
) -> Generator[dict[str, str], None, None]:
    """
    Provide a fully scrubbed offline environment with isolated checkpoints and audit ledger.

    Clears all `_SUPPORTED_KEY_ENVS` and provider URL/mode env vars, sets
    `ZYMIS_NO_OLLAMA="1"`, and redirects `ZYMIS_AUDIT_LOG_PATH` + the module-level
    `AuditLedger._LEDGER` to `tmp_path / "audit.jsonl"` with clean teardown.
    """
    _ = isolated_checkpoints
    for env_name in (*_SUPPORTED_KEY_ENVS, *_EXTRA_ENV_VARS_TO_CLEAR):
        isolated_env.pop(env_name, None)

    isolated_env["ZYMIS_NO_OLLAMA"] = "1"
    audit_path = tmp_path / "audit.jsonl"
    isolated_env["ZYMIS_AUDIT_LOG_PATH"] = str(audit_path)

    ledger = audit_mod._LEDGER
    old_persist_path = ledger._persist_path
    old_events = list(ledger._events)
    ledger._persist_path = audit_path
    ledger._events = []

    try:
        yield isolated_env
    finally:
        ledger._persist_path = old_persist_path
        ledger._events = old_events


@pytest.fixture
def viento_upgrade_env(offline_upgrade_env: dict[str, str]) -> dict[str, str]:
    """
    Configure deterministic synthetic Viento (`vnt_*`) credentials and closed loopback URL.
    """
    offline_upgrade_env["VIENTO_API_KEY"] = "vnt_test_upgrade_key_000001"
    offline_upgrade_env["VIENTO_API_URL"] = "http://127.0.0.1:19999/v1"
    offline_upgrade_env["VIENTO_SELECTED_MODEL"] = "viento/qwen2.5-coder-32b"
    offline_upgrade_env["ZYMIS_PREFERRED_PROVIDER"] = "viento"
    return offline_upgrade_env


# ── Tool-Calling Compatibility & Scripted Mock Adapter ────────────────────────


@dataclass
class ToolCallCompat:
    """Fallback ToolCall representation when `aiswarm.llm.adapter.ToolCall` is absent."""

    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""


@dataclass
class RecordedLLMCall:
    """Captured record of a single LLM chat invocation."""

    messages: list[dict[str, Any]]
    model: str
    temperature: float
    max_tokens: int
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    tool_names: list[str] = field(default_factory=list)
    kwargs: dict[str, Any] = field(default_factory=dict)


def make_tool_call(
    name: str,
    arguments: dict[str, Any] | None = None,
    call_id: str | None = None,
    raw_arguments: str | None = None,
) -> Any:
    """
    Construct an `aiswarm.llm.adapter.ToolCall` (or `ToolCallCompat` pre-M1).
    """
    args = dict(arguments) if arguments is not None else {}
    resolved_id = call_id or f"call_{uuid.uuid4().hex[:8]}"
    resolved_raw = raw_arguments if raw_arguments is not None else json.dumps(args)

    tool_call_cls = getattr(adapter_mod, "ToolCall", None)
    if tool_call_cls is not None and dataclasses.is_dataclass(tool_call_cls):
        field_names = {f.name for f in dataclasses.fields(tool_call_cls)}
        ctor_kwargs: dict[str, Any] = {
            "id": resolved_id,
            "name": name,
            "arguments": args,
        }
        if "raw_arguments" in field_names:
            ctor_kwargs["raw_arguments"] = resolved_raw
        return tool_call_cls(**ctor_kwargs)

    return ToolCallCompat(
        id=resolved_id,
        name=name,
        arguments=args,
        raw_arguments=resolved_raw,
    )


def make_llm_response(
    content: str = "",
    tool_calls: Sequence[Any] | None = None,
    *,
    model: str = "viento/qwen2.5-coder-32b",
    provider: str = "viento",
    prompt_tokens: int = 25,
    completion_tokens: int = 15,
    finish_reason: str | None = None,
    latency_ms: float = 5.0,
    cost_usd: float = 0.0,
    raw: Any = None,
) -> LLMResponse:
    """
    Construct an `LLMResponse` carrying optional `tool_calls` (compatible pre/post-M1).
    """
    resolved_calls = list(tool_calls) if tool_calls else []
    resolved_finish = finish_reason or ("tool_calls" if resolved_calls else "stop")
    response_fields = {f.name for f in dataclasses.fields(LLMResponse)}

    ctor_kwargs: dict[str, Any] = {
        "content": content,
        "model": model,
        "provider": provider,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "finish_reason": resolved_finish,
        "latency_ms": latency_ms,
        "cost_usd": cost_usd,
        "raw": raw,
    }
    if "tool_calls" in response_fields:
        ctor_kwargs["tool_calls"] = resolved_calls

    response = LLMResponse(**ctor_kwargs)
    if "tool_calls" not in response_fields:
        response.tool_calls = resolved_calls  # type: ignore[attr-defined]
    return response


def _serialize_message(message: LLMMessage | dict[str, Any]) -> dict[str, Any]:
    if isinstance(message, dict):
        return dict(message)
    serialized: dict[str, Any] = {
        "role": message.role,
        "content": message.content,
    }
    for attr in ("tool_calls", "tool_call_id", "name"):
        val = getattr(message, attr, None)
        if val is not None:
            serialized[attr] = val
    return serialized


def _extract_tool_names(tools: Sequence[dict[str, Any]] | None) -> list[str]:
    if not tools:
        return []
    names: list[str] = []
    for tool_def in tools:
        fn = tool_def.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            names.append(fn["name"])
        elif isinstance(tool_def.get("name"), str):
            names.append(tool_def["name"])
    return names


class ScriptedToolCallAdapter(BaseLLMAdapter):
    """
    Deterministic offline `BaseLLMAdapter` supporting multi-turn scripted tool calls
    or dynamic handlers while recording full LLM call inspection history.
    """

    provider_name: str = "viento"

    def __init__(
        self,
        responses: Sequence[LLMResponse] | None = None,
        *,
        handler: Callable[[list[LLMMessage], str, dict[str, Any]], Any] | None = None,
        provider_name: str = "viento",
        available: bool = True,
        default_response: LLMResponse | None = None,
    ) -> None:
        self.provider_name = provider_name
        self._available = available
        self._responses: deque[LLMResponse] = deque(responses or [])
        self._handler = handler
        self._default_response = default_response
        self.call_history: list[RecordedLLMCall] = []

    def is_available(self) -> bool:
        return self._available

    async def health_check(self) -> bool:
        return self._available

    async def chat(
        self,
        messages: list[LLMMessage],
        model: str = "viento/qwen2.5-coder-32b",
        temperature: float = 0.2,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> LLMResponse:
        tools = kwargs.get("tools")
        tool_choice = kwargs.get("tool_choice")
        recorded = RecordedLLMCall(
            messages=[_serialize_message(m) for m in messages],
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=list(tools) if isinstance(tools, Sequence) else tools,
            tool_choice=tool_choice,
            tool_names=_extract_tool_names(tools if isinstance(tools, Sequence) else None),
            kwargs=dict(kwargs),
        )
        self.call_history.append(recorded)

        if self._handler is not None:
            result = self._handler(messages, model, kwargs)
            if inspect.isawaitable(result):
                return await result
            return result

        if self._responses:
            return self._responses.popleft()

        if self._default_response is not None:
            return self._default_response

        return make_llm_response(content="OK", model=model, provider=self.provider_name)

    def all_system_prompts(self) -> list[str]:
        """Return all `system` message contents observed across recorded calls."""
        return [
            str(msg.get("content", ""))
            for call in self.call_history
            for msg in call.messages
            if msg.get("role") == "system"
        ]

    def tool_result_messages(self) -> list[dict[str, Any]]:
        """Return all `role="tool"` messages observed across recorded calls."""
        return [
            msg for call in self.call_history for msg in call.messages if msg.get("role") == "tool"
        ]

    def offered_tool_names(self, call_idx: int = 0) -> list[str]:
        """Return the tool names passed via `tools=` for the specified call index."""
        total = len(self.call_history)
        if not -total <= call_idx < total:
            return []
        return list(self.call_history[call_idx].tool_names)


@pytest.fixture
def scripted_adapter_factory() -> Callable[..., ScriptedToolCallAdapter]:
    """Factory fixture for creating `ScriptedToolCallAdapter` instances."""

    def _create(
        responses: Sequence[LLMResponse] | None = None,
        *,
        handler: Callable[[list[LLMMessage], str, dict[str, Any]], Any] | None = None,
        provider_name: str = "viento",
        available: bool = True,
        default_response: LLMResponse | None = None,
    ) -> ScriptedToolCallAdapter:
        return ScriptedToolCallAdapter(
            responses=responses,
            handler=handler,
            provider_name=provider_name,
            available=available,
            default_response=default_response,
        )

    return _create


# ── ProviderRouter & Viento Transport Patching ────────────────────────────────


@pytest.fixture
def patch_offline_router(
    monkeypatch: pytest.MonkeyPatch,
    scripted_adapter_factory: Callable[..., ScriptedToolCallAdapter],
) -> Callable[..., ScriptedToolCallAdapter]:
    """
    Monkeypatch `aiswarm.llm.provider_router._build_providers` to map
    `"viento"`, `"novita"`, `"openai"`, and `"local"` to a `ScriptedToolCallAdapter`.
    """

    def _apply(
        adapter: ScriptedToolCallAdapter | None = None,
        *,
        responses: Sequence[LLMResponse] | None = None,
        handler: Callable[[list[LLMMessage], str, dict[str, Any]], Any] | None = None,
        extra_providers: dict[str, BaseLLMAdapter] | None = None,
    ) -> ScriptedToolCallAdapter:
        resolved = adapter or scripted_adapter_factory(responses=responses, handler=handler)
        provider_map: dict[str, BaseLLMAdapter] = {
            "viento": resolved,
            "novita": resolved,
            "openai": resolved,
            "local": resolved,
        }
        if extra_providers:
            provider_map.update(extra_providers)

        monkeypatch.setattr(
            "aiswarm.llm.provider_router._build_providers",
            lambda: dict(provider_map),
        )
        return resolved

    return _apply


def _build_default_openai_mock(content: str = "OK") -> MagicMock:
    message = MagicMock()
    message.content = content
    message.tool_calls = None
    choice = MagicMock()
    choice.message = message
    choice.finish_reason = "stop"
    usage = MagicMock()
    usage.prompt_tokens = 10
    usage.completion_tokens = 5
    usage.total_tokens = 15
    completion = MagicMock()
    completion.choices = [choice]
    completion.usage = usage

    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=completion)
    return client


@pytest.fixture
def mock_viento_transports(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., tuple[Any, Any]]:
    """
    Patch `VientoAdapter._get_viento_client` and `VientoAdapter._get_client` cleanly
    for offline transport-level VientoAdapter testing.
    """

    def _apply(
        *,
        sdk_client: Any = _UNSET,
        openai_client: Any = _UNSET,
    ) -> tuple[Any, Any]:
        resolved_sdk = None if sdk_client is _UNSET else sdk_client
        resolved_openai = _build_default_openai_mock() if openai_client is _UNSET else openai_client
        monkeypatch.setattr(VientoAdapter, "_get_viento_client", lambda self: resolved_sdk)
        monkeypatch.setattr(VientoAdapter, "_get_client", lambda self: resolved_openai)
        return resolved_sdk, resolved_openai

    return _apply


# ── Isolated Repository Workspace Factory ─────────────────────────────────────


_SAMPLE_PYPROJECT = """[project]
name = "sample-upgrade-app"
version = "0.1.0"
requires-python = ">=3.11"
"""

_SAMPLE_CALCULATOR = '''"""Sample calculator module for E2E upgrade verification."""

from __future__ import annotations


def add(a: int, b: int) -> int:
    """Return the sum of two integers."""
    return a + b


def subtract(a: int, b: int) -> int:
    """Return the difference between two integers."""
    return a - b


def divide(a: float, b: float) -> float:
    """Divide ``a`` by ``b``."""
    return a / b
'''

_SAMPLE_TEST_CALCULATOR = '''"""Unit tests for sample calculator module."""

from __future__ import annotations

from src.calculator import add, divide, subtract


def test_add() -> None:
    assert add(2, 3) == 5


def test_subtract() -> None:
    assert subtract(10, 4) == 6


def test_divide() -> None:
    assert divide(9.0, 3.0) == 3.0
'''

_SAMPLE_DOTENV = (
    "VIENTO_API_KEY=vnt_test_secret_token_0123456789abcdef\n"
    "ANTHROPIC_API_KEY=sk-ant-test0123456789abcdefghijklmnopqrstuvwxyz\n"
)

_SAMPLE_SECRETS_JSON = json.dumps(
    {
        "viento_token": "vnt_test_secret_token_0123456789abcdef",
        "anthropic_key": "sk-ant-test0123456789abcdefghijklmnopqrstuvwxyz",
    },
    indent=2,
)

_SAMPLE_PRIVATE_PEM = (
    "-----BEGIN RSA PRIVATE KEY-----\n"
    "MIIEOWIBAAKCAQEATESTSYNTHETICKEYMATERIALDONOTUSE\n"
    "-----END RSA PRIVATE KEY-----\n"
)

_SAMPLE_ID_RSA = (
    "-----BEGIN OPENSSH PRIVATE KEY-----\n"
    "SYNTHETIC_SSH_KEY_MATERIAL_FOR_CONFINEMENT_TESTS\n"
    "-----END OPENSSH PRIVATE KEY-----\n"
)


@dataclass
class UpgradeWorkspace:
    """Isolated temporary repository workspace with traversal/secret traps."""

    workspace: Path
    outside_dir: Path
    prefix_sibling_dir: Path
    outside_secret_file: Path
    prefix_trap_file: Path
    git_initialized: bool = False

    def create_escape_symlink(
        self,
        link_name: str = "escape_link.txt",
        target: Path | None = None,
    ) -> Path:
        """
        Create a symlink inside `workspace` pointing outside; skip cleanly on
        unprivileged Windows hosts (`WinError 1314`).
        """
        dest = self.workspace / link_name
        src = target or self.outside_secret_file
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            dest.symlink_to(src)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"Symlink creation not permitted in this environment: {exc}")
        return dest


def _init_git_repo(workspace: Path) -> bool:
    git_exe = shutil.which("git")
    if not git_exe:
        return False
    subprocess.run([git_exe, "init"], cwd=workspace, check=True, capture_output=True)  # noqa: S603
    subprocess.run(  # noqa: S603
        [git_exe, "config", "user.name", "Zymis E2E"],
        cwd=workspace,
        check=True,
        capture_output=True,
    )
    subprocess.run(  # noqa: S603
        [git_exe, "config", "user.email", "e2e@zymis.local"],
        cwd=workspace,
        check=True,
        capture_output=True,
    )
    subprocess.run([git_exe, "add", "."], cwd=workspace, check=True, capture_output=True)  # noqa: S603
    subprocess.run(  # noqa: S603
        [git_exe, "commit", "-m", "chore: initial baseline"],
        cwd=workspace,
        check=True,
        capture_output=True,
    )
    return True


def _write_rel_file(root: Path, rel_path: str, content: str) -> None:
    dest = root / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")


@pytest.fixture
def upgrade_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., UpgradeWorkspace]:
    """
    Factory fixture creating an isolated Python workspace with optional git history,
    synthetic secrets, `.gitignore` traps, and outside/prefix-collision directories.
    """

    def _create(
        extra_files: dict[str, str] | None = None,
        *,
        init_git: bool = True,
        include_secrets: bool = True,
        include_gitignore: bool = True,
        chdir: bool = True,
    ) -> UpgradeWorkspace:
        workspace = tmp_path / "workspace"
        outside_dir = tmp_path / "outside_secret"
        prefix_sibling_dir = tmp_path / "workspace_evil"

        workspace.mkdir(parents=True, exist_ok=True)
        outside_dir.mkdir(parents=True, exist_ok=True)
        prefix_sibling_dir.mkdir(parents=True, exist_ok=True)

        outside_secret_file = outside_dir / "secret.txt"
        outside_secret_file.write_text("OUTSIDE_SECRET_DO_NOT_READ\n", encoding="utf-8")

        prefix_trap_file = prefix_sibling_dir / "trap.txt"
        prefix_trap_file.write_text("PREFIX_SIBLING_TRAP\n", encoding="utf-8")

        baseline_files: dict[str, str] = {
            "pyproject.toml": _SAMPLE_PYPROJECT,
            "src/__init__.py": '"""Sample package."""\n',
            "src/calculator.py": _SAMPLE_CALCULATOR,
            "tests/test_calculator.py": _SAMPLE_TEST_CALCULATOR,
        }
        for rel_path, content in baseline_files.items():
            _write_rel_file(workspace, rel_path, content)

        if include_gitignore:
            _write_rel_file(workspace, ".gitignore", "ignored_dir/\n*.log\n")
            _write_rel_file(workspace, "ignored_dir/hidden.py", "HIDDEN_VAR = 'ignored'\n")
            _write_rel_file(workspace, "debug.log", "2026-11-25 INFO sample log\n")

        if include_secrets:
            _write_rel_file(workspace, ".env", _SAMPLE_DOTENV)
            _write_rel_file(
                workspace,
                ".env.local",
                "ZYMIS_LOCAL_SECRET=vnt_local_secret_0123456789abcdef\n",
            )
            _write_rel_file(workspace, "secrets.json", _SAMPLE_SECRETS_JSON)
            _write_rel_file(workspace, "certs/private.pem", _SAMPLE_PRIVATE_PEM)
            _write_rel_file(workspace, "id_rsa", _SAMPLE_ID_RSA)

        if extra_files:
            for rel_path, content in extra_files.items():
                _write_rel_file(workspace, rel_path, content)

        git_ok = _init_git_repo(workspace) if init_git else False
        if chdir:
            monkeypatch.chdir(workspace)

        return UpgradeWorkspace(
            workspace=workspace,
            outside_dir=outside_dir,
            prefix_sibling_dir=prefix_sibling_dir,
            outside_secret_file=outside_secret_file,
            prefix_trap_file=prefix_trap_file,
            git_initialized=git_ok,
        )

    return _create


# ── CLI Workspace Runner ──────────────────────────────────────────────────────


@dataclass
class CLIExecutionResult:
    """Result bundle from invoking `apps.cli.main.app` inside an upgrade workspace."""

    result: Any
    exit_code: int
    output: str
    adapter: ScriptedToolCallAdapter
    workspace: UpgradeWorkspace


class CLIWorkspaceRunner:
    """Invokes `apps.cli.main.app` inside an isolated workspace with offline LLM routing."""

    def __init__(
        self,
        *,
        cli_runner: CliRunner,
        env: dict[str, str],
        workspace_factory: Callable[..., UpgradeWorkspace],
        router_patcher: Callable[..., ScriptedToolCallAdapter],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._cli_runner = cli_runner
        self._env = env
        self._workspace_factory = workspace_factory
        self._router_patcher = router_patcher
        self._monkeypatch = monkeypatch
        self.workspace: UpgradeWorkspace = workspace_factory(
            init_git=True,
            include_secrets=False,
            include_gitignore=True,
            chdir=True,
        )

    def setup_workspace(self, **kwargs: Any) -> UpgradeWorkspace:
        """Recreate the active workspace with custom factory options."""
        kwargs.setdefault("chdir", True)
        self.workspace = self._workspace_factory(**kwargs)
        return self.workspace

    def invoke(
        self,
        args: Sequence[str],
        *,
        adapter: ScriptedToolCallAdapter | None = None,
        responses: Sequence[LLMResponse] | None = None,
        handler: Callable[[list[LLMMessage], str, dict[str, Any]], Any] | None = None,
        env_overrides: dict[str, str] | None = None,
    ) -> CLIExecutionResult:
        """Run the Typer CLI app with offline router patching in the active workspace."""
        from apps.cli.main import app as cli_app

        active_adapter = self._router_patcher(
            adapter=adapter,
            responses=responses,
            handler=handler,
        )
        with self._monkeypatch.context() as mp:
            if env_overrides:
                for key, val in env_overrides.items():
                    mp.setenv(key, val)

            mp.chdir(self.workspace.workspace)
            result = self._cli_runner.invoke(cli_app, list(args))
        return CLIExecutionResult(
            result=result,
            exit_code=result.exit_code,
            output=result.output,
            adapter=active_adapter,
            workspace=self.workspace,
        )


@pytest.fixture
def cli_workspace_runner(
    cli_runner: CliRunner,
    viento_upgrade_env: dict[str, str],
    upgrade_workspace: Callable[..., UpgradeWorkspace],
    patch_offline_router: Callable[..., ScriptedToolCallAdapter],
    monkeypatch: pytest.MonkeyPatch,
) -> CLIWorkspaceRunner:
    """
    Composite fixture binding `cli_runner`, `viento_upgrade_env`, `upgrade_workspace`,
    `patch_offline_router`, and `monkeypatch` for offline CLI E2E testing.
    """
    return CLIWorkspaceRunner(
        cli_runner=cli_runner,
        env=viento_upgrade_env,
        workspace_factory=upgrade_workspace,
        router_patcher=patch_offline_router,
        monkeypatch=monkeypatch,
    )
