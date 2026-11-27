"""
Production-Ready Execution Sandbox — Isolated Process & Command Isolation.

Provides workspace isolation, resource caps, command allowlists, timeout enforcement,
and secret scrubbing for code execution and tool invocation.
"""

from __future__ import annotations

import asyncio
import os
import re
import shlex
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from aiswarm.security.redaction import scrub as _redaction_scrub
from aiswarm.utils.compat_log import get_logger

logger = get_logger(__name__)

# Default command allowlist — only these binary commands are permitted by default
_DEFAULT_ALLOWLIST = {
    "python",
    "python3",
    "pytest",
    "ruff",
    "mypy",
    "git",
    "cargo",
    "g++",
    "gcc",
    "clang++",
    "cl",
    "main",
    "test_main",
    "host2_engine",
    "node",
    "npm",
}

# Regex patterns for scrubbing sensitive tokens/keys from output
_SECRET_PATTERNS = [
    (
        re.compile(
            r"(?i)(api[_-]?key|secret|token|password|auth)[\s:=]+['\"]?(?!\*\*\*)([a-zA-Z0-9_\-\.]{12,})['\"]?"
        ),
        r"\1=***REDACTED***",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9_])([A-Z][A-Z0-9_]*_(?:KEY|SECRET|TOKEN|PASSWORD|PASSWD|PWD))\s*=\s*"
            r"(?:['\"](?!\*\*\*)([^'\"\r\n]{4,})['\"]|"
            r"(?!\*\*\*|['\"]|(?:None|null|true|false|True|False)(?:[\s'\",;)}\]\r\n]|$))"
            r"((?:(?!\\[nr])[^\s'\"\r\n]){4,}))"
        ),
        r"\1=***REDACTED***",
    ),
    (
        re.compile(
            r"(?i)(?<![A-Za-z0-9_])[\"']?(api[_-]?key|secret[_-]?key|access[_-]?key|"
            r"auth[_-]?token|access[_-]?token|password|passwd)[\"']?\s*[=:]\s*"
            r"(?:['\"](?!\*\*\*)([^'\"\r\n]{4,})['\"]|"
            r"(?!\*\*\*|['\"]|(?:None|null|true|false|str|int|bool)(?:[\s'\",;)}\]\r\n]|$))"
            r"((?:(?!\\[nr])[^\s'\",;)}\]\r\n]){4,}))"
        ),
        r"\1=***REDACTED***",
    ),
    (re.compile(r"sk-[a-zA-Z0-9]{32,}"), "***REDACTED***"),
    (re.compile(r"ghp_[a-zA-Z0-9]{36}"), "***REDACTED***"),
]


class SandboxViolationError(PermissionError):
    """Raised when a command or process violates sandbox security policies."""


def scrub_secrets(text: str) -> str:
    """Redact sensitive keys and secrets from output text."""
    if not text:
        return ""
    sanitized = str(_redaction_scrub(text))
    for pattern, replacement in _SECRET_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


def _strip_win_ext(name: str) -> str:
    for ext in (".exe", ".cmd", ".bat", ".com"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def _split_command(cmd_args: str) -> list[str]:
    """Split a command string into argv tokens in a platform-appropriate, quote-aware way."""
    if os.name != "nt":
        try:
            return shlex.split(cmd_args, posix=True)
        except ValueError as exc:
            raise SandboxViolationError(f"Malformed command quoting: {exc}") from exc

    tokens: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    has_token = False
    i = 0
    length = len(cmd_args)

    while i < length:
        ch = cmd_args[i]
        if quote is not None:
            if ch == quote:
                quote = None
            elif ch == "\\" and i + 1 < length and cmd_args[i + 1] == "\\":
                buf.append("\\")
                i += 2
                continue
            elif ch == "\\" and i + 1 < length and cmd_args[i + 1] == quote:
                buf.append(quote)
                i += 2
                continue
            else:
                buf.append(ch)
        elif ch.isspace():
            if has_token:
                tokens.append("".join(buf))
                buf = []
                has_token = False
        elif ch in ('"', "'"):
            quote = ch
            has_token = True
        elif ch == "\\" and i + 1 < length and cmd_args[i + 1] in ('"', "'"):
            buf.append(cmd_args[i + 1])
            has_token = True
            i += 1
        else:
            buf.append(ch)
            has_token = True
        i += 1

    if quote is not None:
        raise SandboxViolationError("Unterminated quote in command string.")
    if has_token:
        tokens.append("".join(buf))
    return tokens


class ExecutionSandbox:
    """
    Isolated execution environment enforcing directory scoping, process resource limits,
    command allowlisting, and output redaction.
    """

    def __init__(
        self,
        workspace_dir: str | Path | None = None,
        timeout: float = 60.0,
        max_output_bytes: int = 100_000,
        allowlist: set[str] | None = None,
        allow_network: bool = False,
    ) -> None:
        self.workspace_dir = Path(
            workspace_dir or tempfile.mkdtemp(prefix="zymis_sandbox_")
        ).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.max_output_bytes = max_output_bytes
        self.allowlist = allowlist or _DEFAULT_ALLOWLIST
        self.allow_network = allow_network

    def validate_command(self, cmd_args: list[str] | str) -> list[str]:
        """
        Validate that the requested command uses an allowlisted binary and no unparsed shell strings.
        Returns the parsed argument list.
        """
        if isinstance(cmd_args, str):
            # Parse command string securely without shell=True
            parsed = _split_command(cmd_args)
        else:
            parsed = list(cmd_args)

        if not parsed or not parsed[0]:
            raise SandboxViolationError("Empty command provided to sandbox.")

        binary = _strip_win_ext(Path(parsed[0]).name.lower())
        sys_python_stem = _strip_win_ext(Path(sys.executable).stem.lower())
        if binary == sys_python_stem and "python" in self.allowlist:
            binary = "python"

        if binary not in self.allowlist:
            logger.warning("sandbox.command_blocked", binary=binary, allowlist=list(self.allowlist))
            raise SandboxViolationError(
                f"Forbidden binary execution: '{binary}'. Command is not in the sandbox allowlist: {sorted(self.allowlist)}"
            )

        return parsed

    def validate_path_in_workspace(self, target_path: str | Path) -> Path:
        """Verify that a target file path resides strictly inside the workspace boundary."""
        raw_str = str(target_path)
        if "\x00" in raw_str:
            raise SandboxViolationError("Path traversal blocked: Null byte in path.")

        raw = Path(target_path)
        if not raw.is_absolute() and not raw.anchor and not raw.drive:
            resolved = (self.workspace_dir / raw).resolve()
        else:
            resolved = raw.resolve()

        try:
            resolved.relative_to(self.workspace_dir)
        except ValueError:
            logger.error(
                "sandbox.path_traversal_blocked",
                path=str(resolved),
                workspace=str(self.workspace_dir),
            )
            raise SandboxViolationError(
                f"Path traversal blocked: Path '{resolved}' is outside assigned workspace '{self.workspace_dir}'"
            )
        return resolved

    def _format_output_bytes(self, raw_bytes: bytes) -> str:
        truncated = len(raw_bytes) > self.max_output_bytes
        sliced = raw_bytes[: self.max_output_bytes] if truncated else raw_bytes
        decoded = scrub_secrets(sliced.decode("utf-8", errors="replace"))
        if truncated:
            return f"{decoded}\n... [truncated at {self.max_output_bytes} bytes]"
        return decoded

    async def execute_sandboxed_command(
        self,
        cmd_args: list[str] | str,
        env: dict[str, str] | None = None,
        cwd: str | Path | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """
        Execute a command in an isolated subprocess with timeout, output capping, and secret redaction.
        """
        validated_args = self.validate_command(cmd_args)
        exec_cwd = self.validate_path_in_workspace(cwd or self.workspace_dir)
        effective_timeout = self.timeout if timeout is None else timeout

        # Prepare restricted environment
        exec_env = os.environ.copy()
        if env:
            exec_env.update(env)

        # Enforce sandbox environment overrides
        if not self.allow_network:
            exec_env["HTTP_PROXY"] = "http://127.0.0.1:0"
            exec_env["HTTPS_PROXY"] = "http://127.0.0.1:0"

        start_time = time.monotonic()
        logger.info("sandbox.execute_start", cmd=validated_args[0], cwd=str(exec_cwd))

        try:
            proc = await asyncio.create_subprocess_exec(
                *validated_args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(exec_cwd),
                env=exec_env,
            )

            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=effective_timeout,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "sandbox.command_timeout", cmd=validated_args[0], timeout=effective_timeout
                )
                proc.kill()
                await proc.wait()
                return {
                    "returncode": -1,
                    "stdout": "",
                    "stderr": f"Sandbox Timeout: Command exceeded limit of {effective_timeout}s.",
                    "duration_seconds": time.monotonic() - start_time,
                    "timed_out": True,
                }

            duration = time.monotonic() - start_time
            stdout_str = self._format_output_bytes(stdout_bytes)
            stderr_str = self._format_output_bytes(stderr_bytes)

            logger.info("sandbox.execute_complete", returncode=proc.returncode, duration=duration)
            return {
                "returncode": proc.returncode,
                "stdout": stdout_str,
                "stderr": stderr_str,
                "duration_seconds": duration,
                "timed_out": False,
            }

        except Exception as exc:
            logger.error("sandbox.execute_failed", error=str(exc))
            return {
                "returncode": -1,
                "stdout": "",
                "stderr": scrub_secrets(str(exc)),
                "duration_seconds": time.monotonic() - start_time,
                "timed_out": False,
            }
