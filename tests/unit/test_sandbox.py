"""
Unit Tests for Execution Sandbox & Isolation.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from aiswarm.security.sandbox import ExecutionSandbox, SandboxViolationError, scrub_secrets


def test_scrub_secrets():
    """Secrets in output should be redacted."""
    raw_output = "Connected with token='MOCK_SECRET_TOKEN_VALUE_12345'"
    sanitized = scrub_secrets(raw_output)
    assert "MOCK_SECRET_TOKEN_VALUE_12345" not in sanitized
    assert "***REDACTED***" in sanitized


def test_scrub_secrets_covers_viento_and_openai_keys():
    """Provider-specific keys like vnt_* and sk-* should be scrubbed."""
    vnt_token = "vnt_" + ("a" * 24)
    oai_token = "sk-" + ("B" * 36)
    sanitized = scrub_secrets(f"vnt={vnt_token} oai={oai_token}")
    assert vnt_token not in sanitized
    assert oai_token not in sanitized


def test_scrub_secrets_covers_short_and_special_char_env_assignments():
    """Short and special-character env/config assignments are scrubbed without clobbering markers."""
    vnt_token = "vnt_" + ("a" * 24)
    raw = f"API_KEY=short1234 MY_API_KEY=p@ss!word#12345 API_TOKEN='{vnt_token}'"
    sanitized = scrub_secrets(raw)
    assert "short1234" not in sanitized
    assert "p@ss!word#12345" not in sanitized
    assert vnt_token not in sanitized
    assert "***VIENTO_KEY***" in sanitized
    assert "API_KEY=***REDACTED***" in sanitized
    assert "MY_API_KEY=***REDACTED***" in sanitized


def test_allowlist_command_validation(tmp_path: Path):
    """Only allowlisted commands should be permitted."""
    sandbox = ExecutionSandbox(workspace_dir=tmp_path)

    # Allowed command
    parsed = sandbox.validate_command(["python", "-c", "print('hello')"])
    assert parsed[0] == "python"

    # Forbidden command
    raised = False
    try:
        sandbox.validate_command(["malicious_binary", "--eval"])
    except SandboxViolationError:
        raised = True
    assert raised is True


def test_command_string_parsing_preserves_windows_backslashes(tmp_path: Path):
    """String command parsing preserves backslashes and handles mid-token quotes."""
    sandbox = ExecutionSandbox(workspace_dir=tmp_path)
    if os.name == "nt":
        cmd = r'C:\Python314\python.exe -m pytest "tests\unit\test_sandbox.py" --flag="a b"'
        parsed = sandbox.validate_command(cmd)
        assert parsed == [
            r"C:\Python314\python.exe",
            "-m",
            "pytest",
            r"tests\unit\test_sandbox.py",
            "--flag=a b",
        ]
    else:
        parsed = sandbox.validate_command(
            'python -m pytest "tests/unit/test_sandbox.py" --flag="a b"'
        )
        assert parsed == ["python", "-m", "pytest", "tests/unit/test_sandbox.py", "--flag=a b"]


def test_command_string_parsing_escaped_backslash_before_quote(tmp_path: Path):
    """Escaped backslashes before a closing quote (\\\\\") do not leave quote open."""
    sandbox = ExecutionSandbox(workspace_dir=tmp_path)
    if os.name == "nt":
        parsed = sandbox.validate_command(r'python sub\script.py --dir="C:\foo\bar\\" --x=1')
        assert parsed == ["python", r"sub\script.py", "--dir=C:\\foo\\bar\\", "--x=1"]
    else:
        parsed = sandbox.validate_command(r'python sub/script.py --dir="/foo/bar\\" --x=1')
        assert parsed == ["python", "sub/script.py", "--dir=/foo/bar\\", "--x=1"]


def test_unterminated_quote_raises_sandbox_violation(tmp_path: Path):
    """Unterminated quotes in string commands must fail validation."""
    sandbox = ExecutionSandbox(workspace_dir=tmp_path)
    with pytest.raises(SandboxViolationError):
        sandbox.validate_command('python -c "print(1)')


def test_sys_executable_and_cmd_extension_allowlisted(tmp_path: Path):
    """sys.executable and .cmd/.bat allowlisted names pass validate_command."""
    sandbox = ExecutionSandbox(workspace_dir=tmp_path)
    assert sandbox.validate_command([sys.executable, "-V"])[0] == sys.executable
    assert sandbox.validate_command(["npm.cmd", "--version"])[0] == "npm.cmd"


def test_path_traversal_validation(tmp_path: Path):
    """Path traversal outside workspace should be blocked."""
    sandbox = ExecutionSandbox(workspace_dir=tmp_path)
    inside_path = tmp_path / "scratch.py"
    inside_path.touch()

    # Valid path inside workspace
    assert sandbox.validate_path_in_workspace(inside_path) == inside_path.resolve()

    # Path outside workspace
    outside_path = tmp_path.parent / "system.sys"
    raised = False
    try:
        sandbox.validate_path_in_workspace(outside_path)
    except SandboxViolationError:
        raised = True
    assert raised is True


def test_relative_path_resolves_against_workspace_dir(tmp_path: Path):
    """Relative paths validate against workspace_dir rather than process cwd."""
    subdir = tmp_path / "sub"
    subdir.mkdir()
    sandbox = ExecutionSandbox(workspace_dir=tmp_path)
    assert sandbox.validate_path_in_workspace("sub") == subdir.resolve()

    with pytest.raises(SandboxViolationError):
        sandbox.validate_path_in_workspace("../outside.txt")

    with pytest.raises(SandboxViolationError):
        sandbox.validate_path_in_workspace("bad\x00path.txt")


async def test_sandboxed_command_execution(tmp_path: Path):
    """Valid sandboxed command should execute safely and return output."""
    sandbox = ExecutionSandbox(workspace_dir=tmp_path)
    result = await sandbox.execute_sandboxed_command(
        [sys.executable, "-c", "print('sandbox_test_ok')"]
    )
    assert result["returncode"] == 0
    assert "sandbox_test_ok" in result["stdout"]
    assert result["timed_out"] is False


async def test_sandboxed_command_truncation_and_timeout_override(tmp_path: Path):
    """Output exceeding max_output_bytes includes truncation notice and timeout override works."""
    sandbox = ExecutionSandbox(workspace_dir=tmp_path, max_output_bytes=40)
    capped = await sandbox.execute_sandboxed_command([sys.executable, "-c", "print('A' * 120)"])
    assert capped["returncode"] == 0
    assert "truncated at 40 bytes" in capped["stdout"]

    timed_out = await sandbox.execute_sandboxed_command(
        [sys.executable, "-c", "import time; time.sleep(2.0)"],
        timeout=0.2,
    )
    assert timed_out["timed_out"] is True
    assert timed_out["returncode"] == -1
