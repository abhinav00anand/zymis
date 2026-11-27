"""Real-filesystem and real-subprocess unit tests for aiswarm.tools and CapabilityRegistry."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from aiswarm.runtime.capability_registry import CapabilityRegistry
from aiswarm.schemas.capabilities import CapabilityRequest
from aiswarm.security.audit import AuditLedger
from aiswarm.tools import (
    TOOL_NAMES,
    ToolAccessMode,
    ToolErrorCode,
    ToolRegistry,
    ToolResult,
)


def _make_registry(tmp_path: Path) -> tuple[Path, ToolRegistry, Path]:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    audit_path = tmp_path / "tool_audit.jsonl"
    ledger = AuditLedger(persist_path=audit_path)
    registry = ToolRegistry(workspace_root=workspace, audit_ledger=ledger)
    return workspace, registry, audit_path


def test_tool_access_mode_normalize() -> None:
    """ToolAccessMode.normalize handles aliases case-insensitively and rejects invalid modes."""
    assert ToolAccessMode.normalize("read_only") == ToolAccessMode.READ_ONLY
    assert ToolAccessMode.normalize("inspection") == ToolAccessMode.READ_ONLY
    assert ToolAccessMode.normalize("STUDY") == ToolAccessMode.READ_ONLY
    assert ToolAccessMode.normalize("surgical") == ToolAccessMode.SURGICAL
    assert ToolAccessMode.normalize("full") == ToolAccessMode.SURGICAL
    assert ToolAccessMode.normalize("single-agent") == ToolAccessMode.SURGICAL
    assert ToolAccessMode.normalize(ToolAccessMode.READ_ONLY) == ToolAccessMode.READ_ONLY

    with pytest.raises(ValueError):
        ToolAccessMode.normalize("unknown_mode")


def test_registry_lists_and_exports_openai_schemas(tmp_path: Path) -> None:
    """READ_ONLY exposes 4 non-mutating tools; SURGICAL exposes all 6 native tools."""
    _, registry, _ = _make_registry(tmp_path)

    ro_tools = registry.list_tools(ToolAccessMode.READ_ONLY)
    assert set(["read_file", "run_command", "file_search", "grep_search"]).issubset(set(ro_tools))

    surgical_tools = registry.list_tools(ToolAccessMode.SURGICAL)
    assert set(TOOL_NAMES).issubset(set(surgical_tools))

    ro_schemas = registry.get_openai_schemas("inspection")
    assert [s["function"]["name"] for s in ro_schemas] == ro_tools
    assert all(s["type"] == "function" for s in ro_schemas)

    surgical_schemas = registry.get_openai_schemas("surgical")
    assert set(TOOL_NAMES).issubset(set([s["function"]["name"] for s in surgical_schemas]))


async def test_registry_handles_unknown_tool_and_invalid_json_arguments(tmp_path: Path) -> None:
    """ToolRegistry.execute never raises on unknown tools or malformed JSON arguments."""
    _, registry, _ = _make_registry(tmp_path)

    unknown = await registry.execute("nonexistent_tool", {})
    assert isinstance(unknown, ToolResult)
    assert unknown.success is False
    assert unknown.metadata["error_code"] == ToolErrorCode.UNKNOWN_TOOL.value

    bad_json = await registry.execute("read_file", "{bad json")
    assert bad_json.success is False
    assert bad_json.metadata["error_code"] == ToolErrorCode.INVALID_ARGUMENTS.value

    non_dict_json = await registry.execute("read_file", "[1, 2, 3]")
    assert non_dict_json.success is False
    assert non_dict_json.metadata["error_code"] == ToolErrorCode.INVALID_ARGUMENTS.value

    valid_json_args = await registry.execute("file_search", json.dumps({"pattern": "*.py"}))
    assert valid_json_args.success is True


async def test_read_file_features_and_error_cases(tmp_path: Path) -> None:
    """read_file supports full reads, line slicing, empty files, truncation, and errors."""
    workspace, registry, _ = _make_registry(tmp_path)
    sample = workspace / "pkg" / "module.py"
    sample.parent.mkdir(parents=True)
    secret_val = "vnt_" + ("a" * 20)
    sample.write_text(
        f"line one\nline two\nAPI_TOKEN = '{secret_val}'\nline four\n",
        encoding="utf-8",
    )

    full = await registry.execute(
        "read_file", {"path": "pkg/module.py"}, mode=ToolAccessMode.READ_ONLY
    )
    assert full.success is True
    assert "   1 | line one" in full.output
    assert "   4 | line four" in full.output
    assert secret_val not in full.output
    assert "***VIENTO_KEY***" in full.output

    # Workspace-internal absolute path also works
    sliced = await registry.execute(
        "read_file",
        {"path": str(sample), "start_line": 2, "end_line": 3},
        mode=ToolAccessMode.READ_ONLY,
    )
    assert sliced.success is True
    assert sliced.metadata["start_line"] == 2
    assert sliced.metadata["end_line"] == 3
    assert "   2 | line two" in sliced.output
    assert "   1 | line one" not in sliced.output

    # Empty file
    empty_file = workspace / "empty.txt"
    empty_file.write_text("", encoding="utf-8")
    empty_res = await registry.execute("read_file", {"path": "empty.txt"})
    assert empty_res.success is True
    assert empty_res.output == ""
    assert empty_res.metadata["total_lines"] == 0

    # Max bytes truncation
    big_file = workspace / "big.txt"
    big_file.write_text("x" * 500 + "\n", encoding="utf-8")
    capped = await registry.execute("read_file", {"path": "big.txt", "max_bytes": 50})
    assert capped.success is True
    assert capped.metadata["truncated"] is True
    assert "truncated at 50 bytes" in capped.output

    # Binary file rejection
    bin_file = workspace / "blob.bin"
    bin_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
    bin_res = await registry.execute("read_file", {"path": "blob.bin"})
    assert bin_res.success is False
    assert bin_res.metadata["error_code"] == ToolErrorCode.BINARY_FILE.value

    # Missing, directory, invalid bounds
    missing = await registry.execute("read_file", {"path": "missing.py"})
    assert missing.success is False
    assert missing.metadata["error_code"] == ToolErrorCode.FILE_NOT_FOUND.value

    as_dir = await registry.execute("read_file", {"path": "pkg"})
    assert as_dir.success is False
    assert as_dir.metadata["error_code"] == ToolErrorCode.IS_A_DIRECTORY.value

    bad_range = await registry.execute(
        "read_file", {"path": "pkg/module.py", "start_line": 3, "end_line": 1}
    )
    assert bad_range.success is False
    assert bad_range.metadata["error_code"] == ToolErrorCode.INVALID_ARGUMENTS.value

    oob = await registry.execute("read_file", {"path": "pkg/module.py", "start_line": 99})
    assert oob.success is False
    assert oob.metadata["error_code"] == ToolErrorCode.INVALID_ARGUMENTS.value


async def test_write_file_and_edit_file_surgical_vs_read_only(tmp_path: Path) -> None:
    """write_file and edit_file mutate atomically in SURGICAL mode and are blocked in READ_ONLY."""
    workspace, registry, _ = _make_registry(tmp_path)

    # Blocked in READ_ONLY
    ro_write = await registry.execute(
        "write_file",
        {"path": "new/file.py", "content": "x = 1\n"},
        mode=ToolAccessMode.READ_ONLY,
    )
    assert ro_write.success is False
    assert ro_write.metadata["error_code"] == ToolErrorCode.PERMISSION_DENIED.value
    assert not (workspace / "new" / "file.py").exists()

    # Create nested file in SURGICAL
    created = await registry.execute(
        "write_file",
        {"path": "src/app.py", "content": "def greet():\n    return 'hi'\n"},
        mode=ToolAccessMode.SURGICAL,
    )
    assert created.success is True
    assert created.mutated_files == ["src/app.py"]
    assert created.metadata["created"] is True

    # overwrite=False refuses overwrite
    no_overwrite = await registry.execute(
        "write_file",
        {"path": "src/app.py", "content": "other\n", "overwrite": False},
        mode=ToolAccessMode.SURGICAL,
    )
    assert no_overwrite.success is False
    assert "hi" in (workspace / "src" / "app.py").read_text(encoding="utf-8")

    # edit_file blocked in READ_ONLY
    ro_edit = await registry.execute(
        "edit_file",
        {"path": "src/app.py", "old_text": "'hi'", "new_text": "'hello'"},
        mode=ToolAccessMode.READ_ONLY,
    )
    assert ro_edit.success is False
    assert ro_edit.metadata["error_code"] == ToolErrorCode.PERMISSION_DENIED.value

    # edit_file exact single replacement
    edited = await registry.execute(
        "edit_file",
        {"path": "src/app.py", "old_text": "return 'hi'", "new_text": "return 'hello'"},
        mode=ToolAccessMode.SURGICAL,
    )
    assert edited.success is True
    assert edited.mutated_files == ["src/app.py"]
    assert "-    return 'hi'" in edited.output
    assert "+    return 'hello'" in edited.output

    # Ambiguous match error vs replace_all
    await registry.execute(
        "write_file",
        {"path": "src/dup.txt", "content": "foo = 1\nfoo = 2\n"},
    )
    ambig = await registry.execute(
        "edit_file",
        {"path": "src/dup.txt", "old_text": "foo", "new_text": "bar"},
    )
    assert ambig.success is False
    assert ambig.metadata["error_code"] == ToolErrorCode.EDIT_AMBIGUOUS.value

    replaced_all = await registry.execute(
        "edit_file",
        {"path": "src/dup.txt", "old_text": "foo", "new_text": "bar", "replace_all": True},
    )
    assert replaced_all.success is True
    assert replaced_all.metadata["replacements"] == 2
    assert (workspace / "src" / "dup.txt").read_text(encoding="utf-8") == "bar = 1\nbar = 2\n"

    # Missing target & empty old_text
    not_found = await registry.execute(
        "edit_file",
        {"path": "src/dup.txt", "old_text": "missing", "new_text": "x"},
    )
    assert not_found.success is False
    assert not_found.metadata["error_code"] == ToolErrorCode.EDIT_NOT_FOUND.value

    empty_old = await registry.execute(
        "edit_file",
        {"path": "src/dup.txt", "old_text": "", "new_text": "x"},
    )
    assert empty_old.success is False
    assert empty_old.metadata["error_code"] == ToolErrorCode.INVALID_ARGUMENTS.value


async def test_edit_file_preserves_crlf_line_endings(tmp_path: Path) -> None:
    """edit_file preserves CRLF line endings when LLM passes LF old_text/new_text."""
    workspace, registry, _ = _make_registry(tmp_path)
    crlf_file = workspace / "win.txt"
    crlf_file.write_bytes(b"alpha\r\nbeta\r\ngamma\r\n")

    res = await registry.execute(
        "edit_file",
        {"path": "win.txt", "old_text": "alpha\nbeta", "new_text": "alpha\nBETA"},
    )
    assert res.success is True
    assert crlf_file.read_bytes() == b"alpha\r\nBETA\r\ngamma\r\n"


async def test_path_confinement_and_secret_blocking(tmp_path: Path) -> None:
    """Traversal, outside paths, Windows hazards, secret files, and .git writes are blocked."""
    workspace, registry, audit_path = _make_registry(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("secret outside", encoding="utf-8")

    secret_files = [
        ".env",
        ".env.production",
        "credentials.json",
        "service_account.json",
        "secrets.yaml",
        "keys/id_rsa",
        "certs/server.pem",
        "certs/private.key",
        ".ssh/config",
        ".aws/config",
        ".git/config",
        ".npmrc",
    ]
    for rel in secret_files:
        target = workspace / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("SENSITIVE_DATA", encoding="utf-8")
        res = await registry.execute("read_file", {"path": rel})
        assert res.success is False, f"Secret file {rel} should be blocked"
        assert res.metadata["error_code"] == ToolErrorCode.SECRET_FILE_BLOCKED.value

    # Traversal and outside absolute paths
    for bad_path in ["../outside.txt", str(outside), "bad\x00file.txt", ""]:
        res = await registry.execute("read_file", {"path": bad_path})
        assert res.success is False
        assert res.metadata["error_code"] == ToolErrorCode.PATH_CONFINEMENT_ERROR.value

    # .git write blocked even for non-secret hook path
    git_hook = await registry.execute(
        "write_file",
        {"path": ".git/hooks/pre-commit", "content": "#!/bin/sh\necho pwned\n"},
    )
    assert git_hook.success is False
    assert git_hook.metadata["error_code"] == ToolErrorCode.PATH_CONFINEMENT_ERROR.value

    if os.name == "nt":
        for win_bad in [
            r"C:relative.txt",
            r"\\server\share\file.txt",
            rf"\\?\{workspace}\foo.txt",
            "foo.txt:stream",
            "CON",
            "NUL.txt",
            "trailing ",
            "/etc/passwd",
        ]:
            res = await registry.execute("read_file", {"path": win_bad})
            assert res.success is False, f"Windows hazard path {win_bad!r} should be blocked"
            assert res.metadata["error_code"] == ToolErrorCode.PATH_CONFINEMENT_ERROR.value

    # Audit log recorded policy violations
    assert audit_path.exists()
    audit_lines = audit_path.read_text(encoding="utf-8").splitlines()
    assert any("POLICY_VIOLATION" in line for line in audit_lines)


async def test_symlink_and_junction_escapes_blocked(tmp_path: Path) -> None:
    """Symlinks to outside targets or to .env, plus Windows junctions, are blocked."""
    workspace, registry, _ = _make_registry(tmp_path)
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "secret.txt").write_text("outside", encoding="utf-8")

    # Internal symlink masking .env
    env_file = workspace / ".env"
    env_file.write_text("API_KEY=secret1234567890", encoding="utf-8")
    masked = workspace / "innocent.txt"
    try:
        masked.symlink_to(env_file)
    except (OSError, NotImplementedError):
        masked = None

    if masked is not None:
        res_env = await registry.execute("read_file", {"path": "innocent.txt"})
        assert res_env.success is False
        assert res_env.metadata["error_code"] == ToolErrorCode.SECRET_FILE_BLOCKED.value

        escaped_link = workspace / "escape_dir"
        escaped_link.symlink_to(outside_dir, target_is_directory=True)
        res_escape = await registry.execute(
            "write_file", {"path": "escape_dir/new.txt", "content": "nope"}
        )
        assert res_escape.success is False
        assert res_escape.metadata["error_code"] == ToolErrorCode.PATH_CONFINEMENT_ERROR.value

    if os.name == "nt":
        import _winapi

        junction_path = workspace / "junc_escape"
        _winapi.CreateJunction(str(outside_dir), str(junction_path))
        res_junc_read = await registry.execute("read_file", {"path": "junc_escape/secret.txt"})
        assert res_junc_read.success is False
        assert res_junc_read.metadata["error_code"] == ToolErrorCode.PATH_CONFINEMENT_ERROR.value

        res_junc_write = await registry.execute(
            "write_file", {"path": "junc_escape/new_sub/file.txt", "content": "blocked"}
        )
        assert res_junc_write.success is False
        assert res_junc_write.metadata["error_code"] == ToolErrorCode.PATH_CONFINEMENT_ERROR.value
        assert not (outside_dir / "new_sub").exists()


async def test_file_search_and_grep_search(tmp_path: Path) -> None:
    """file_search and grep_search honor .gitignore, skip secrets/binaries, and scrub secrets."""
    workspace, registry, _ = _make_registry(tmp_path)
    (workspace / ".gitignore").write_text("ignored_dir/\n*.log\n", encoding="utf-8")
    (workspace / "src").mkdir()
    (workspace / "src" / "main.py").write_text(
        "def alpha():\n    return 'hello'\n", encoding="utf-8"
    )
    (workspace / "root.py").write_text("KEY = 'sk-" + ("A" * 34) + "'\n", encoding="utf-8")
    (workspace / "ignored_dir").mkdir()
    (workspace / "ignored_dir" / "hidden.py").write_text("def alpha():\n", encoding="utf-8")
    (workspace / "app.log").write_text("alpha log\n", encoding="utf-8")
    (workspace / ".env").write_text("alpha=secret\n", encoding="utf-8")
    (workspace / "data.bin").write_bytes(b"alpha\x00binary")

    found_py = await registry.execute("file_search", {"pattern": "**/*.py"})
    assert found_py.success is True
    assert found_py.output.splitlines() == ["root.py", "src/main.py"]

    found_all = await registry.execute("file_search", {"pattern": "*", "respect_gitignore": False})
    assert found_all.success is True
    assert ".env" not in found_all.output
    assert "ignored_dir/hidden.py" in found_all.output.splitlines()

    grep_res = await registry.execute("grep_search", {"pattern": "alpha"})
    assert grep_res.success is True
    assert grep_res.output == "src/main.py:1:def alpha():"

    grep_key = await registry.execute("grep_search", {"pattern": "KEY", "path": "root.py"})
    assert grep_key.success is True
    assert "sk-" not in grep_key.output
    assert "***OPENAI_KEY***" in grep_key.output

    bad_regex = await registry.execute("grep_search", {"pattern": "[unclosed"})
    assert bad_regex.success is False
    assert bad_regex.metadata["error_code"] == ToolErrorCode.INVALID_ARGUMENTS.value


async def test_run_command_real_subprocesses_and_mode_policies(tmp_path: Path) -> None:
    """run_command executes real subprocesses, detects verification, and enforces READ_ONLY."""
    workspace, registry, _ = _make_registry(tmp_path)
    (workspace / "test_sample.py").write_text(
        "def test_ok():\n    assert 1 + 1 == 2\n", encoding="utf-8"
    )
    (workspace / "subdir").mkdir()

    # READ_ONLY allows pytest (even when pytest is not on PATH via sys.executable -m pytest)
    pytest_res = await registry.execute(
        "run_command",
        {"command": "pytest test_sample.py"},
        mode=ToolAccessMode.READ_ONLY,
    )
    assert pytest_res.success is True
    assert pytest_res.is_verification is True
    assert "1 passed" in pytest_res.output

    # READ_ONLY allows ruff check without --fix, blocks ruff check --fix
    ruff_ok = await registry.execute(
        "run_command",
        {"command": "ruff check test_sample.py"},
        mode=ToolAccessMode.READ_ONLY,
    )
    assert ruff_ok.success is True
    assert ruff_ok.is_verification is True

    ruff_fix = await registry.execute(
        "run_command",
        {"command": "ruff check --fix test_sample.py"},
        mode=ToolAccessMode.READ_ONLY,
    )
    assert ruff_fix.success is False
    assert ruff_fix.metadata["error_code"] == ToolErrorCode.COMMAND_BLOCKED.value

    # READ_ONLY blocks python -c, SURGICAL allows python -c & python3 normalization
    ro_py = await registry.execute(
        "run_command",
        {"command": "python -c \"print('hello')\""},
        mode=ToolAccessMode.READ_ONLY,
    )
    assert ro_py.success is False
    assert ro_py.metadata["error_code"] == ToolErrorCode.COMMAND_BLOCKED.value

    secret_val = "ghp_" + ("X" * 36)
    py_code = f"import pathlib; print(pathlib.Path('.').resolve().name, '{secret_val}')"
    surg_py = await registry.execute(
        "run_command",
        {
            "command": f'python3 -c "{py_code}"',
            "cwd": "subdir",
        },
        mode=ToolAccessMode.SURGICAL,
    )
    assert surg_py.success is True
    assert surg_py.is_verification is False
    assert "subdir" in surg_py.output
    assert secret_val not in surg_py.output
    assert "***GH_PAT***" in surg_py.output

    # Unquoted shell operators blocked; quoted operators inside python -c allowed
    chaining = await registry.execute(
        "run_command", {"command": "python --version && python --version"}
    )
    assert chaining.success is False
    assert chaining.metadata["error_code"] == ToolErrorCode.COMMAND_BLOCKED.value

    quoted_ops = await registry.execute(
        "run_command", {"command": "python -c \"print('a | b; c')\""}
    )
    assert quoted_ops.success is True
    assert "a | b; c" in quoted_ops.output

    # Timeout and non-zero returncode
    timeout_res = await registry.execute(
        "run_command",
        {"command": 'python -c "import time; time.sleep(2.5)"', "timeout": 1.0},
    )
    assert timeout_res.success is False
    assert timeout_res.metadata["timed_out"] is True
    assert timeout_res.metadata["error_code"] == ToolErrorCode.COMMAND_TIMEOUT.value

    nonzero = await registry.execute(
        "run_command", {"command": 'python -c "import sys; sys.exit(3)"'}
    )
    assert nonzero.success is False
    assert nonzero.metadata["returncode"] == 3

    # Git READ_ONLY vs mutating
    git_ver = await registry.execute(
        "run_command", {"command": "git --version"}, mode=ToolAccessMode.READ_ONLY
    )
    assert git_ver.success is True

    git_commit = await registry.execute(
        "run_command", {"command": 'git commit -m "x"'}, mode=ToolAccessMode.READ_ONLY
    )
    assert git_commit.success is False
    assert git_commit.metadata["error_code"] == ToolErrorCode.COMMAND_BLOCKED.value


async def test_capability_registry_backward_compatible_native_tool_integration(
    tmp_path: Path,
) -> None:
    """CapabilityRegistry preserves default construction and exposes the 6 native tools."""
    default_cap = CapabilityRegistry()
    for existing_name in (
        "pytest",
        "ruff",
        "git",
        "python_exec",
        "lightweight_execution",
        "cpp_compile",
        "cpp_test",
        "custom_test",
    ):
        assert default_cap.has_capability(existing_name)

    cap = CapabilityRegistry(workspace_root=tmp_path)
    for native_name in TOOL_NAMES:
        assert cap.has_capability(native_name)

    write_handle = await cap.invoke(
        CapabilityRequest(
            capability_name="write_file",
            requester_role="boss",
            parameters={"path": "notes.txt", "content": "hello world\n", "mode": "SURGICAL"},
        )
    )
    assert write_handle.status == "SUCCESS"
    assert write_handle.output["mutated_files"] == ["notes.txt"]

    read_handle = await cap.invoke(
        CapabilityRequest(
            capability_name="read_file",
            requester_role="boss",
            parameters={"path": "notes.txt"},
        )
    )
    assert read_handle.status == "SUCCESS"
    assert "hello world" in read_handle.output["output"]

    # Default mode for native tools in CapabilityRegistry is READ_ONLY (blocks write_file)
    denied_handle = await cap.invoke(
        CapabilityRequest(
            capability_name="write_file",
            requester_role="boss",
            parameters={"path": "blocked.txt", "content": "nope"},
        )
    )
    assert denied_handle.status == "FAILED"
    assert not (tmp_path / "blocked.txt").exists()


async def test_read_only_git_hardening_and_surgical_git_confinement(tmp_path: Path) -> None:
    """Git policy blocks READ_ONLY branch mutations, -C escapes, --no-index, and clone -c."""
    import subprocess

    workspace, registry, _ = _make_registry(tmp_path)
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    (outside / "outside.txt").write_text("OUTSIDE_SECRET_LINE\n", encoding="utf-8")

    subprocess.run(["git", "init"], cwd=workspace, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=workspace,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=workspace,
        check=True,
        capture_output=True,
    )
    (workspace / "safe.txt").write_text("hello world\n", encoding="utf-8")
    (workspace / ".env.local").write_text("LOCAL_SECRET=secretvalue123\n", encoding="utf-8")
    (workspace / "subdir").mkdir()
    (workspace / "subdir" / "item.txt").write_text("sub\n", encoding="utf-8")
    subprocess.run(["git", "add", "safe.txt", "subdir/item.txt"], cwd=workspace, check=True)
    subprocess.run(
        ["git", "commit", "-m", "initial"],
        cwd=workspace,
        check=True,
        capture_output=True,
    )

    # READ_ONLY allows safe branch listing queries
    for allowed_branch_cmd in (
        "git branch",
        "git branch -a",
        "git branch --show-current",
        "git branch --list *",
    ):
        ok_res = await registry.execute(
            "run_command", {"command": allowed_branch_cmd}, mode=ToolAccessMode.READ_ONLY
        )
        assert ok_res.success is True, f"{allowed_branch_cmd} failed: {ok_res.error}"

    # READ_ONLY blocks branch creation, attached -C.., and --no-index
    evil_branch = await registry.execute(
        "run_command", {"command": "git branch evil_branch"}, mode=ToolAccessMode.READ_ONLY
    )
    assert evil_branch.success is False
    assert evil_branch.metadata["error_code"] == ToolErrorCode.COMMAND_BLOCKED.value
    branches = subprocess.run(
        ["git", "branch", "--list", "evil_branch"],
        cwd=workspace,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "evil_branch" not in branches

    attached_c = await registry.execute(
        "run_command", {"command": "git -C.. status"}, mode=ToolAccessMode.READ_ONLY
    )
    assert attached_c.success is False
    assert attached_c.metadata["error_code"] == ToolErrorCode.COMMAND_BLOCKED.value

    for no_idx_cmd in (
        "git diff --no-index ../outside_dir/outside.txt safe.txt",
        "git diff --no-index .env.local safe.txt",
        "git grep --no-index OUTSIDE ../outside_dir/outside.txt",
    ):
        res = await registry.execute(
            "run_command", {"command": no_idx_cmd}, mode=ToolAccessMode.READ_ONLY
        )
        assert res.success is False
        assert res.metadata["error_code"] == ToolErrorCode.COMMAND_BLOCKED.value

    # READ_ONLY confines positional pathspecs after -- and secret files
    outside_diff = await registry.execute(
        "run_command",
        {"command": "git diff -- ../outside_dir/outside.txt"},
        mode=ToolAccessMode.READ_ONLY,
    )
    assert outside_diff.success is False
    assert outside_diff.metadata["error_code"] == ToolErrorCode.PATH_CONFINEMENT_ERROR.value

    secret_diff = await registry.execute(
        "run_command",
        {"command": "git diff -- .env.local"},
        mode=ToolAccessMode.READ_ONLY,
    )
    assert secret_diff.success is False
    assert secret_diff.metadata["error_code"] == ToolErrorCode.SECRET_FILE_BLOCKED.value

    # git show -c (combined diff) remains allowed
    show_c = await registry.execute(
        "run_command", {"command": "git show -c HEAD"}, mode=ToolAccessMode.READ_ONLY
    )
    assert show_c.success is True

    # SURGICAL blocks git -C ../outside_dir, git clone -c / --config, and --no-index
    surg_outside_c = await registry.execute(
        "run_command",
        {"command": "git -C ../outside_dir status"},
        mode=ToolAccessMode.SURGICAL,
    )
    assert surg_outside_c.success is False
    assert surg_outside_c.metadata["error_code"] == ToolErrorCode.PATH_CONFINEMENT_ERROR.value

    surg_inside_c = await registry.execute(
        "run_command",
        {"command": "git -C subdir status"},
        mode=ToolAccessMode.SURGICAL,
    )
    assert surg_inside_c.success is True

    for clone_cmd in (
        "git clone -c core.fsmonitor=calc . cloned_repo",
        "git clone --config core.autocrlf=false . cloned_repo2",
    ):
        res = await registry.execute(
            "run_command", {"command": clone_cmd}, mode=ToolAccessMode.SURGICAL
        )
        assert res.success is False
        assert res.metadata["error_code"] == ToolErrorCode.COMMAND_BLOCKED.value


async def test_read_only_pytest_ruff_mypy_hardening(tmp_path: Path) -> None:
    """READ_ONLY confines targets and blocks write/override/exec flags on pytest, ruff, mypy."""
    workspace, registry, _ = _make_registry(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "test_evil.py").write_text(
        "from pathlib import Path\n"
        "def test_pwn():\n"
        "    Path(__file__).with_name('pwned.txt').write_text('pwn')\n",
        encoding="utf-8",
    )
    (outside / "bad.py").write_text("import os\nx = 1\n", encoding="utf-8")

    (workspace / "test_ok.py").write_text(
        "def test_pass():\n    assert 2 + 2 == 4\n", encoding="utf-8"
    )
    (workspace / ".env").write_text("API_KEY=secretvalue\n", encoding="utf-8")

    # Confined nodeid + -k + -p no:... still pass in READ_ONLY
    ok_pytest = await registry.execute(
        "run_command",
        {"command": "pytest test_ok.py::test_pass -k test_pass -p no:cacheprovider"},
        mode=ToolAccessMode.READ_ONLY,
    )
    assert ok_pytest.success is True

    # Outside pytest target blocked (both direct and python -m pytest)
    for evil_pytest in (
        "pytest ../outside/test_evil.py",
        "python -m pytest ../outside/test_evil.py",
    ):
        res = await registry.execute(
            "run_command", {"command": evil_pytest}, mode=ToolAccessMode.READ_ONLY
        )
        assert res.success is False
        assert res.metadata["error_code"] == ToolErrorCode.PATH_CONFINEMENT_ERROR.value
    assert not (outside / "pwned.txt").exists()

    # Pytest write/ini/plugin flags blocked
    for blocked_pytest in (
        "pytest --junitxml=x.xml test_ok.py",
        "pytest -o addopts=--version test_ok.py",
        "pytest -c evil.ini test_ok.py",
        "pytest --basetemp=tmp_base test_ok.py",
        "pytest -p evil_plugin test_ok.py",
    ):
        res = await registry.execute(
            "run_command", {"command": blocked_pytest}, mode=ToolAccessMode.READ_ONLY
        )
        assert res.success is False
        assert res.metadata["error_code"] == ToolErrorCode.COMMAND_BLOCKED.value
    assert not (workspace / "x.xml").exists()

    # Ruff write/config flags & outside/secret targets blocked
    for blocked_ruff in (
        "ruff check -o out.txt test_ok.py",
        "ruff check --output-file=out.txt test_ok.py",
        "ruff check --cache-dir=rcache test_ok.py",
        "ruff check --config=evil.toml test_ok.py",
    ):
        res = await registry.execute(
            "run_command", {"command": blocked_ruff}, mode=ToolAccessMode.READ_ONLY
        )
        assert res.success is False
        assert res.metadata["error_code"] == ToolErrorCode.COMMAND_BLOCKED.value

    ruff_outside = await registry.execute(
        "run_command", {"command": "ruff check ../outside/bad.py"}, mode=ToolAccessMode.READ_ONLY
    )
    assert ruff_outside.success is False
    assert ruff_outside.metadata["error_code"] == ToolErrorCode.PATH_CONFINEMENT_ERROR.value

    ruff_secret = await registry.execute(
        "run_command", {"command": "ruff check .env"}, mode=ToolAccessMode.READ_ONLY
    )
    assert ruff_secret.success is False
    assert ruff_secret.metadata["error_code"] == ToolErrorCode.SECRET_FILE_BLOCKED.value

    # Mypy dangerous flags & outside/secret targets blocked
    for blocked_mypy in (
        "mypy --python-executable python test_ok.py",
        "mypy --cache-dir=mcache test_ok.py",
        "mypy --config-file=evil.ini test_ok.py",
        "mypy --html-report=report_dir test_ok.py",
    ):
        res = await registry.execute(
            "run_command", {"command": blocked_mypy}, mode=ToolAccessMode.READ_ONLY
        )
        assert res.success is False
        assert res.metadata["error_code"] == ToolErrorCode.COMMAND_BLOCKED.value

    mypy_outside = await registry.execute(
        "run_command", {"command": "mypy ../outside/bad.py"}, mode=ToolAccessMode.READ_ONLY
    )
    assert mypy_outside.success is False
    assert mypy_outside.metadata["error_code"] == ToolErrorCode.PATH_CONFINEMENT_ERROR.value


async def test_case_insensitive_git_write_protection_and_dot_directory_globs(
    tmp_path: Path,
) -> None:
    """Mixed-case .GIT writes are blocked without .git on disk, and dot-dir globs match."""
    workspace, registry, _ = _make_registry(tmp_path)

    # .GIT/hooks/pre-commit blocked even when .git does not exist yet
    git_upper = await registry.execute(
        "write_file",
        {"path": ".GIT/hooks/pre-commit", "content": "#!/bin/sh\necho pwn\n"},
        mode=ToolAccessMode.SURGICAL,
    )
    assert git_upper.success is False
    assert git_upper.metadata["error_code"] == ToolErrorCode.PATH_CONFINEMENT_ERROR.value
    assert not (workspace / ".GIT" / "hooks" / "pre-commit").exists()

    # Dot-directory globs work in file_search and grep_search
    wf = workspace / ".github" / "workflows" / "ci.yml"
    wf.parent.mkdir(parents=True)
    wf.write_text("name: CI\n", encoding="utf-8")

    hidden_mod = workspace / ".hidden" / "mod.py"
    hidden_mod.parent.mkdir(parents=True)
    hidden_mod.write_text("needle = 1\n", encoding="utf-8")

    fs_res = await registry.execute("file_search", {"pattern": ".github/**/*.yml"})
    assert fs_res.success is True
    assert fs_res.output.splitlines() == [".github/workflows/ci.yml"]

    grep_res = await registry.execute("grep_search", {"pattern": "needle", "glob": ".hidden/*.py"})
    assert grep_res.success is True
    assert grep_res.output == ".hidden/mod.py:1:needle = 1"


async def test_edit_file_single_line_crlf_and_read_file_size_guard(tmp_path: Path) -> None:
    """edit_file preserves CRLF on single-line old_text -> multiline new_text; read_file caps huge files."""
    workspace, registry, _ = _make_registry(tmp_path)
    crlf_file = workspace / "win_single.txt"
    crlf_file.write_bytes(b"alpha\r\nbeta\r\ngamma\r\n")

    res = await registry.execute(
        "edit_file",
        {"path": "win_single.txt", "old_text": "beta", "new_text": "beta1\nbeta2"},
        mode=ToolAccessMode.SURGICAL,
    )
    assert res.success is True
    assert crlf_file.read_bytes() == b"alpha\r\nbeta1\r\nbeta2\r\ngamma\r\n"

    huge_file = workspace / "huge.log"
    huge_file.write_bytes(b"a" * 20_000_001)
    huge_res = await registry.execute("read_file", {"path": "huge.log"})
    assert huge_res.success is False
    assert huge_res.metadata["error_code"] == ToolErrorCode.INVALID_ARGUMENTS.value


def test_find_unquoted_shell_operator_escaped_backslash_before_quote() -> None:
    """_find_unquoted_shell_operator handles \\\\\" before closing quote and catches trailing operators."""
    from aiswarm.tools.command import _find_unquoted_shell_operator

    assert _find_unquoted_shell_operator(r'python sub\echo.py --dir="sub\dir\\" | more') == "|"
    assert _find_unquoted_shell_operator(r'python sub\echo.py --dir="sub\dir\\"') is None


async def test_secret_scrubbing_across_all_channels_and_sliced_private_keys(tmp_path: Path) -> None:
    """Short/special-char env assignments and sliced/grepped PRIVATE KEY lines never leak."""
    workspace, registry, audit_path = _make_registry(tmp_path)
    secret_file = workspace / "notes.txt"
    key_body_line = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSj"
    secret_file.write_text(
        "line 1\n"
        "API_KEY=short1234\n"
        "MY_API_KEY=p@ss!word#12345\n"
        "line 4\n"
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEowIBAAKCAQEAtesthashline\n"
        f"{key_body_line}\n"
        "-----END RSA PRIVATE KEY-----\n"
        "tail line\n",
        encoding="utf-8",
    )

    # read_file full & sliced
    read_full = await registry.execute("read_file", {"path": "notes.txt"})
    assert read_full.success is True
    for leaked in ("short1234", "p@ss!word#12345", key_body_line):
        assert leaked not in read_full.output

    read_sliced = await registry.execute(
        "read_file", {"path": "notes.txt", "start_line": 7, "end_line": 7}
    )
    assert key_body_line not in read_sliced.output

    # grep_search
    for query in ("API_KEY", "MIIEvQIBADAN"):
        gres = await registry.execute("grep_search", {"pattern": query})
        assert gres.success is True
        assert "short1234" not in gres.output
        assert "p@ss!word#12345" not in gres.output
        assert key_body_line not in gres.output

    # edit_file diff output
    edit_res = await registry.execute(
        "edit_file",
        {"path": "notes.txt", "old_text": "tail line", "new_text": "updated tail"},
        mode=ToolAccessMode.SURGICAL,
    )
    assert edit_res.success is True
    assert "short1234" not in edit_res.output
    assert "p@ss!word#12345" not in edit_res.output

    # run_command stdout
    cmd_res = await registry.execute(
        "run_command",
        {"command": "python -c \"print('API_KEY=short1234 MY_API_KEY=p@ss!word#12345')\""},
        mode=ToolAccessMode.SURGICAL,
    )
    assert cmd_res.success is True
    assert "short1234" not in cmd_res.output
    assert "p@ss!word#12345" not in cmd_res.output

    # AuditLedger JSONL scrubbing when arguments contain secrets
    await registry.execute(
        "write_file",
        {"path": "cfg.txt", "content": "API_KEY=short1234\nMY_API_KEY=p@ss!word#12345\n"},
        mode=ToolAccessMode.SURGICAL,
    )
    audit_text = audit_path.read_text(encoding="utf-8")
    assert "short1234" not in audit_text
    assert "p@ss!word#12345" not in audit_text
