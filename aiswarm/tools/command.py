"""Workspace-confined command execution tool backed by ExecutionSandbox."""

from __future__ import annotations

import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from aiswarm.security.sandbox import SandboxViolationError
from aiswarm.tools.base import ToolAccessMode, ToolErrorCode, ToolResult, ToolSpec
from aiswarm.tools.security import (
    PathConfinementError,
    SecretAccessError,
    WorkspaceSecurityPolicy,
)

_MIN_TIMEOUT_SECONDS = 1.0
_MAX_TIMEOUT_SECONDS = 300.0

_READ_ONLY_GIT_SUBCOMMANDS: frozenset[str] = frozenset(
    {
        "status",
        "log",
        "diff",
        "show",
        "rev-parse",
        "ls-files",
        "blame",
        "shortlog",
        "describe",
        "grep",
        "branch",
        "tag",
    }
)
_GIT_ALWAYS_BLOCKED_FLAGS: frozenset[str] = frozenset(
    {
        "--config",
        "--config-env",
        "--exec-path",
        "--upload-pack",
        "--receive-pack",
    }
)
_GIT_READ_ONLY_BLOCKED_GLOBAL_FLAGS: frozenset[str] = frozenset(
    {
        *_GIT_ALWAYS_BLOCKED_FLAGS,
        "-c",
        "-C",
        "--git-dir",
        "--work-tree",
    }
)
_GIT_BRANCH_MUTATING_FLAGS: frozenset[str] = frozenset(
    {
        "-d",
        "-D",
        "-m",
        "-M",
        "-c",
        "-C",
        "-f",
        "-u",
        "--delete",
        "--force",
        "--move",
        "--copy",
        "--edit-description",
        "--set-upstream-to",
        "--unset-upstream",
        "--create-reflog",
        "--track",
        "--no-track",
    }
)
_GIT_BRANCH_MUTATING_SHORT_CHARS: frozenset[str] = frozenset(
    {"d", "D", "m", "M", "c", "C", "f", "u"}
)
_GIT_BRANCH_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--contains",
        "--no-contains",
        "--merged",
        "--no-merged",
        "--points-at",
        "--sort",
        "--format",
        "--color",
        "--column",
        "--abbrev",
    }
)
_GIT_TAG_MUTATING_FLAGS: frozenset[str] = frozenset(
    {
        "-d",
        "-f",
        "-a",
        "-s",
        "-u",
        "-m",
        "-F",
        "--delete",
        "--force",
        "--annotate",
        "--sign",
        "--local-user",
        "--message",
        "--file",
        "--cleanup",
        "--create-reflog",
    }
)
_GIT_TAG_MUTATING_SHORT_CHARS: frozenset[str] = frozenset({"d", "f", "a", "s", "u", "m", "F"})
_GIT_TAG_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--contains",
        "--no-contains",
        "--merged",
        "--no-merged",
        "--points-at",
        "--sort",
        "--format",
        "--color",
        "--column",
    }
)
_GIT_READ_ONLY_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-n",
        "--max-count",
        "--skip",
        "--since",
        "--after",
        "--until",
        "--before",
        "--author",
        "--committer",
        "--grep",
        "--grep-reflog",
        "-S",
        "-G",
        "-L",
        "-e",
        "-U",
        "--unified",
        "--abbrev",
        "--format",
        "--pretty",
        "--date",
        "--color",
        "--diff-filter",
        "--relative",
        "-C",
        "-M",
        "--find-renames",
        "--find-copies",
        "--word-diff-regex",
        "--max-depth",
        "--threads",
        "-A",
        "-B",
        "--exclude",
        "--exclude-standard",
    }
)
_GIT_READ_ONLY_PATH_FLAGS: frozenset[str] = frozenset({"-f", "--file", "--exclude-from", "-O"})
_PYTEST_READ_ONLY_BLOCKED_FLAGS: frozenset[str] = frozenset(
    {
        "--junitxml",
        "--junit-xml",
        "--basetemp",
        "-c",
        "--config-file",
        "--rootdir",
        "-o",
        "--override-ini",
        "--cache-clear",
        "--log-file",
        "--cov-report",
        "--html",
        "--self-contained-html",
        "--resultlog",
    }
)
_PYTEST_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-k",
        "-m",
        "-W",
        "--tb",
        "--maxfail",
        "--durations",
        "--durations-min",
        "-n",
        "--dist",
        "--tx",
        "--rsyncdir",
        "--confcutdir",
        "--ignore",
        "--ignore-glob",
        "--deselect",
        "--lfnf",
        "--last-failed-no-failures",
        "--verbosity",
        "--color",
        "--code-highlight",
        "--show-capture",
        "--import-mode",
        "--assert",
        "--log-level",
        "--log-format",
        "--log-date-format",
        "--log-cli-level",
        "--log-cli-format",
        "--log-cli-date-format",
        "--cov",
        "--cov-config",
        "--cov-fail-under",
        "--timeout",
        "--timeout-method",
        "--capture",
        "-p",
    }
)
_RUFF_READ_ONLY_BLOCKED_FLAGS: frozenset[str] = frozenset(
    {
        "--fix",
        "--unsafe-fixes",
        "--fix-only",
        "--add-noqa",
        "-o",
        "--output-file",
        "--cache-dir",
        "--config",
    }
)
_RUFF_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--select",
        "--ignore",
        "--extend-select",
        "--extend-ignore",
        "--per-file-ignores",
        "--extend-per-file-ignores",
        "--exclude",
        "--extend-exclude",
        "--include",
        "--extend-include",
        "--output-format",
        "--target-version",
        "--line-length",
        "--stdin-filename",
        "--fixable",
        "--unfixable",
        "--dummy-variable-rgx",
        "--builtins",
        "--typing-modules",
        "--src",
        "--extension",
    }
)
_MYPY_READ_ONLY_BLOCKED_FLAGS: frozenset[str] = frozenset(
    {
        "--install-types",
        "--non-interactive",
        "--python-executable",
        "--cache-dir",
        "--config-file",
        "--txt-report",
        "--html-report",
        "--xml-report",
        "--junit-xml",
        "--cobertura-xml-report",
        "--linecount-report",
        "--linecoverage-report",
        "--lineprecision-report",
        "--any-exprs-report",
        "-c",
        "--command",
        "--shadow-file",
    }
)
_MYPY_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-p",
        "--package",
        "-m",
        "--module",
        "--python-version",
        "--platform",
        "--follow-imports",
        "--follow-imports-for-stubs",
        "--exclude",
        "--custom-typeshed-dir",
        "--mypy-path",
        "--output",
        "--always-true",
        "--always-false",
        "--enable-error-code",
        "--disable-error-code",
        "--package-root",
        "--junit-format",
        "--show-column-numbers",
    }
)
_VERIFICATION_PYTHON_MODULES: frozenset[str] = frozenset(
    {
        "pytest",
        "unittest",
        "ruff",
        "mypy",
        "py_compile",
        "compileall",
    }
)


def _strip_win_ext(name: str) -> str:
    for ext in (".exe", ".cmd", ".bat", ".com"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def _find_unquoted_shell_operator(command: str) -> str | None:
    """Detect shell chaining, piping, redirection, or subshell syntax outside quotes."""
    quote: str | None = None
    i = 0
    length = len(command)

    while i < length:
        ch = command[i]
        if quote is not None:
            if ch == quote:
                quote = None
            elif ch == "\\" and i + 1 < length and command[i + 1] == "\\":
                i += 2
                continue
            elif ch == "\\" and i + 1 < length and command[i + 1] == quote:
                i += 2
                continue
            i += 1
            continue

        if ch in ('"', "'"):
            quote = ch
            i += 1
            continue
        if ch == "\\" and i + 1 < length and command[i + 1] in ('"', "'"):
            i += 2
            continue

        two = command[i : i + 2]
        if two in ("&&", "||", ">>", "$("):
            return two
        if ch in (";", "|", ">", "<", "`", "\n", "\r"):
            return repr(ch) if ch in ("\n", "\r") else ch
        i += 1

    return None


def _normalize_command_args(argv: list[str]) -> tuple[list[str], str]:
    """Normalize python/python3 and missing-from-PATH Python tools to sys.executable."""
    normalized = list(argv)
    raw_bin = normalized[0]
    has_sep = "/" in raw_bin or "\\" in raw_bin
    bin_stem = _strip_win_ext(Path(raw_bin).name.lower())
    sys_stem = _strip_win_ext(Path(sys.executable).stem.lower())

    if bin_stem == sys_stem or bin_stem in {"python", "python3"}:
        logical_tool = "python"
        if not has_sep or bin_stem == "python3":
            normalized[0] = sys.executable
    elif bin_stem in {"pytest", "ruff", "mypy"} and not has_sep and shutil.which(raw_bin) is None:
        logical_tool = bin_stem
        normalized = [sys.executable, "-m", bin_stem, *normalized[1:]]
    else:
        logical_tool = bin_stem

    return normalized, logical_tool


def _strip_git_pathspec_magic(raw: str) -> str:
    if raw.startswith(":(") and ")" in raw:
        return raw.split(")", 1)[1]
    if raw.startswith(":"):
        parts = raw.split(":", 2)
        if len(parts) == 3:
            return parts[2]
    return raw


def _validate_glob_pathspec(security: WorkspaceSecurityPolicy, inner: str) -> None:
    if not inner:
        return
    if inner.startswith(("\\\\", "//", "/", "\\")):
        raise PathConfinementError(f"Rooted or UNC git pathspec is blocked: '{inner}'.")
    raw_path = Path(inner)
    if raw_path.is_absolute() or raw_path.drive or ".." in raw_path.parts:
        raise PathConfinementError(f"Escaping git pathspec is blocked: '{inner}'.")
    if security.is_secret_path(raw_path):
        raise SecretAccessError(f"Access to secret pathspec '{inner}' is blocked.")
    prefix_parts: list[str] = []
    for part in raw_path.parts:
        if any(ch in part for ch in ("*", "?", "[")):
            break
        prefix_parts.append(part)
    if prefix_parts:
        security.resolve_path(
            "/".join(prefix_parts),
            allow_root=True,
            check_secret=True,
            for_write=False,
        )


def _validate_git_pathspec(
    security: WorkspaceSecurityPolicy,
    raw_arg: str,
    *,
    after_double_dash: bool,
    subcmd: str,
) -> None:
    inner = _strip_git_pathspec_magic(raw_arg)
    if not inner:
        return

    is_win_drive = os.name == "nt" and len(inner) >= 2 and inner[1] == ":" and inner[0].isalpha()
    if ":" in inner and not is_win_drive:
        rev_path = inner.split(":", 1)[1]
        if rev_path:
            rev_obj = Path(rev_path)
            if (
                ".." in rev_obj.parts
                or rev_obj.is_absolute()
                or bool(rev_obj.drive)
                or rev_path.startswith(("\\\\", "//", "/", "\\", "~"))
                or security.is_secret_path(rev_obj)
            ):
                security.resolve_path(rev_path, allow_root=True, check_secret=True, for_write=False)
        return

    raw_path = Path(inner)
    looks_like_path = (
        after_double_dash
        or subcmd in {"ls-files", "blame"}
        or "/" in inner
        or "\\" in inner
        or inner.startswith((".", "~"))
        or ".." in raw_path.parts
        or raw_path.is_absolute()
        or bool(raw_path.drive)
        or security.is_secret_path(raw_path)
    )
    if not looks_like_path:
        try:
            looks_like_path = (security.workspace_root / inner).exists()
        except OSError:
            looks_like_path = False

    if not looks_like_path:
        return

    if any(ch in inner for ch in ("*", "?", "[")):
        _validate_glob_pathspec(security, inner)
    else:
        security.resolve_path(inner, allow_root=True, check_secret=True, for_write=False)


def _validate_git_args(
    args: list[str],
    security: WorkspaceSecurityPolicy,
    mode: ToolAccessMode,
) -> str | None:
    """Validate git invocation against global exec-flag blocks, confinement, and READ_ONLY rules."""
    if not args:
        return "Bare 'git' invocation without subcommand is not permitted."

    for arg in args:
        flag_head = arg.split("=", 1)[0]
        if flag_head in _GIT_ALWAYS_BLOCKED_FLAGS:
            return f"Git flag '{arg}' is blocked for security."

    subcmd: str | None = None
    subcmd_idx = -1
    idx = 0
    while idx < len(args):
        arg = args[idx]
        if arg == "--":
            break
        flag_head = arg.split("=", 1)[0]
        if arg in {"--version", "-v", "--help"} and len(args) == 1:
            return None
        if flag_head == "-c" or (flag_head.startswith("-c") and len(flag_head) > 2):
            return f"Git flag '{arg}' is blocked for security."
        if flag_head == "-C" or (flag_head.startswith("-C") and len(flag_head) > 2):
            if mode == ToolAccessMode.READ_ONLY:
                return f"Git flag '{arg}' is blocked for security."
            if flag_head == "-C":
                if idx + 1 >= len(args):
                    return "Git flag '-C' requires a directory argument."
                target_dir = args[idx + 1]
                idx += 2
            else:
                target_dir = arg[2:]
                idx += 1
            if not target_dir.strip():
                return "Git flag '-C' requires a non-empty directory argument."
            security.resolve_path(target_dir, allow_root=True, check_secret=False, for_write=False)
            continue
        if flag_head in {"--git-dir", "--work-tree"}:
            if mode == ToolAccessMode.READ_ONLY:
                return f"Git flag '{arg}' is blocked for security."
            if "=" in arg:
                target_dir = arg.split("=", 1)[1]
                idx += 1
            else:
                if idx + 1 >= len(args):
                    return f"Git flag '{flag_head}' requires a directory argument."
                target_dir = args[idx + 1]
                idx += 2
            if not target_dir.strip():
                return f"Git flag '{flag_head}' requires a non-empty directory argument."
            security.resolve_path(target_dir, allow_root=True, check_secret=False, for_write=False)
            continue
        if flag_head in {"--namespace", "--super-prefix", "--list-cmds"} and "=" not in arg:
            idx += 2
            continue
        if not arg.startswith("-"):
            subcmd = arg
            subcmd_idx = idx
            break
        idx += 1

    tail_args = args[subcmd_idx + 1 :] if subcmd is not None else []
    if subcmd == "clone":
        for arg in tail_args:
            if arg == "--":
                break
            flag_head = arg.split("=", 1)[0]
            if flag_head == "-c" or (flag_head.startswith("-c") and len(flag_head) > 2):
                return f"Git clone config flag '{arg}' is blocked for security."

    if subcmd in {"diff", "grep"}:
        for arg in tail_args:
            if arg == "--":
                break
            if arg.split("=", 1)[0] == "--no-index":
                return f"Git '{subcmd} --no-index' is blocked for workspace confinement."

    if mode != ToolAccessMode.READ_ONLY:
        return None

    if subcmd is None:
        return "Git invocation in READ_ONLY mode requires an explicit read-only subcommand."
    if subcmd not in _READ_ONLY_GIT_SUBCOMMANDS:
        return f"Git subcommand '{subcmd}' is not permitted in READ_ONLY mode."

    if subcmd == "branch":
        allowed_list_mode = False
        for arg in tail_args:
            if arg == "--":
                break
            flag_head = arg.split("=", 1)[0]
            if flag_head in {"-l", "--list"}:
                allowed_list_mode = True
            if flag_head in _GIT_BRANCH_MUTATING_FLAGS or (
                arg.startswith("-")
                and not arg.startswith("--")
                and any(ch in _GIT_BRANCH_MUTATING_SHORT_CHARS for ch in arg[1:])
            ):
                return f"Mutating git branch flag '{arg}' is blocked in READ_ONLY mode."
        b_idx = 0
        while b_idx < len(tail_args):
            arg = tail_args[b_idx]
            if arg == "--":
                if b_idx + 1 < len(tail_args) and not allowed_list_mode:
                    return "Creating or modifying git branches is blocked in READ_ONLY mode."
                break
            flag_head = arg.split("=", 1)[0]
            if flag_head in _GIT_BRANCH_VALUE_FLAGS and "=" not in arg:
                b_idx += 2
                continue
            if not arg.startswith("-") and not allowed_list_mode:
                return "Creating or modifying git branches is blocked in READ_ONLY mode."
            b_idx += 1

    if subcmd == "tag":
        allowed_list_mode = False
        for arg in tail_args:
            if arg == "--":
                break
            flag_head = arg.split("=", 1)[0]
            if flag_head in {"-l", "--list"}:
                allowed_list_mode = True
            if flag_head in _GIT_TAG_MUTATING_FLAGS or (
                arg.startswith("-")
                and not arg.startswith("--")
                and any(ch in _GIT_TAG_MUTATING_SHORT_CHARS for ch in arg[1:])
            ):
                return f"Mutating git tag flag '{arg}' is blocked in READ_ONLY mode."
        t_idx = 0
        while t_idx < len(tail_args):
            arg = tail_args[t_idx]
            if arg == "--":
                if t_idx + 1 < len(tail_args) and not allowed_list_mode:
                    return "Creating git tags is blocked in READ_ONLY mode."
                break
            flag_head = arg.split("=", 1)[0]
            if flag_head in _GIT_TAG_VALUE_FLAGS and "=" not in arg:
                t_idx += 2
                continue
            if not arg.startswith("-") and not allowed_list_mode:
                return "Creating git tags is blocked in READ_ONLY mode."
            t_idx += 1

    after_double_dash = False
    t_idx = 0
    while t_idx < len(tail_args):
        arg = tail_args[t_idx]
        if not after_double_dash and arg == "--":
            after_double_dash = True
            t_idx += 1
            continue
        if not after_double_dash:
            flag_head = arg.split("=", 1)[0]
            if flag_head in {"-o", "--output", "--ext-diff"}:
                return f"Git output/external-diff flag '{arg}' is blocked in READ_ONLY mode."
            if flag_head in _GIT_READ_ONLY_PATH_FLAGS:
                if "=" in arg:
                    path_val = arg.split("=", 1)[1]
                    t_idx += 1
                elif t_idx + 1 < len(tail_args):
                    path_val = tail_args[t_idx + 1]
                    t_idx += 2
                else:
                    return f"Git flag '{flag_head}' requires a path argument."
                security.resolve_path(path_val, allow_root=True, check_secret=True, for_write=False)
                continue
            if (
                arg.startswith("-f")
                and not arg.startswith("--")
                and len(arg) > 2
                and subcmd == "grep"
            ):
                security.resolve_path(arg[2:], allow_root=True, check_secret=True, for_write=False)
                t_idx += 1
                continue
            if flag_head in _GIT_READ_ONLY_VALUE_FLAGS and "=" not in arg:
                t_idx += 2
                continue
            if arg.startswith("-"):
                t_idx += 1
                continue

        if subcmd in {"diff", "grep", "show", "log", "ls-files", "blame", "status"}:
            _validate_git_pathspec(
                security,
                arg,
                after_double_dash=after_double_dash,
                subcmd=subcmd,
            )
        t_idx += 1

    return None


def _validate_pytest_args(
    sub_args: list[str],
    security: WorkspaceSecurityPolicy,
    mode: ToolAccessMode,
) -> str | None:
    if mode != ToolAccessMode.READ_ONLY:
        return None
    after_double_dash = False
    idx = 0
    while idx < len(sub_args):
        arg = sub_args[idx]
        if not after_double_dash and arg == "--":
            after_double_dash = True
            idx += 1
            continue
        if not after_double_dash:
            flag_head = arg.split("=", 1)[0]
            if flag_head in _PYTEST_READ_ONLY_BLOCKED_FLAGS:
                return f"Pytest flag '{arg}' is blocked in READ_ONLY mode."
            if (
                (arg.startswith("-c") or arg.startswith("-o"))
                and not arg.startswith("--")
                and len(arg) > 2
            ):
                return f"Pytest flag '{arg}' is blocked in READ_ONLY mode."
            if arg == "-p":
                if idx + 1 >= len(sub_args) or not sub_args[idx + 1].startswith("no:"):
                    return (
                        "Pytest plugin flag '-p' is blocked in READ_ONLY mode "
                        "(only '-p no:...' is permitted)."
                    )
                idx += 2
                continue
            if arg.startswith("-p") and not arg.startswith("--") and len(arg) > 2:
                if not arg[2:].startswith("no:"):
                    return (
                        f"Pytest plugin flag '{arg}' is blocked in READ_ONLY mode "
                        "(only '-p no:...' is permitted)."
                    )
                idx += 1
                continue
            if flag_head in {"--ignore", "--confcutdir", "--cov-config"}:
                if "=" in arg:
                    path_val = arg.split("=", 1)[1]
                    idx += 1
                elif idx + 1 < len(sub_args):
                    path_val = sub_args[idx + 1]
                    idx += 2
                else:
                    return f"Pytest flag '{flag_head}' requires a path argument."
                security.resolve_path(path_val, allow_root=True, check_secret=True, for_write=False)
                continue
            if flag_head in _PYTEST_VALUE_FLAGS and "=" not in arg:
                idx += 2
                continue
            if arg.startswith("-"):
                idx += 1
                continue

        target_path = arg.split("::", 1)[0]
        if target_path:
            security.resolve_path(target_path, allow_root=True, check_secret=True, for_write=False)
        idx += 1
    return None


def _validate_ruff_args(
    sub_args: list[str],
    security: WorkspaceSecurityPolicy,
    mode: ToolAccessMode,
) -> str | None:
    if mode != ToolAccessMode.READ_ONLY:
        return None
    if not sub_args:
        return "Ruff invocation in READ_ONLY mode requires a read-only subcommand."
    if sub_args in (["--version"], ["version"]):
        return None
    subcmd = sub_args[0]
    if subcmd not in {"check", "format"}:
        return f"Ruff subcommand '{subcmd}' is not permitted in READ_ONLY mode."

    has_format_readonly_flag = False
    after_double_dash = False
    idx = 1
    while idx < len(sub_args):
        arg = sub_args[idx]
        if not after_double_dash and arg == "--":
            after_double_dash = True
            idx += 1
            continue
        if not after_double_dash:
            flag_head = arg.split("=", 1)[0]
            if flag_head in _RUFF_READ_ONLY_BLOCKED_FLAGS or (
                arg.startswith("-o") and not arg.startswith("--") and len(arg) > 2
            ):
                return f"Ruff flag '{arg}' is blocked in READ_ONLY mode."
            if subcmd == "format" and flag_head in {"--check", "--diff"}:
                has_format_readonly_flag = True
            if flag_head in _RUFF_VALUE_FLAGS and "=" not in arg:
                idx += 2
                continue
            if arg.startswith("-"):
                idx += 1
                continue

        security.resolve_path(arg, allow_root=True, check_secret=True, for_write=False)
        idx += 1

    if subcmd == "format" and not has_format_readonly_flag:
        return "ruff format without '--check' or '--diff' is blocked in READ_ONLY mode."
    return None


def _validate_mypy_args(
    sub_args: list[str],
    security: WorkspaceSecurityPolicy,
    mode: ToolAccessMode,
) -> str | None:
    if mode != ToolAccessMode.READ_ONLY:
        return None
    after_double_dash = False
    idx = 0
    while idx < len(sub_args):
        arg = sub_args[idx]
        if not after_double_dash and arg == "--":
            after_double_dash = True
            idx += 1
            continue
        if not after_double_dash:
            flag_head = arg.split("=", 1)[0]
            if flag_head in _MYPY_READ_ONLY_BLOCKED_FLAGS or (
                arg.startswith("-c") and not arg.startswith("--") and len(arg) > 2
            ):
                return f"Mypy flag '{arg}' is blocked in READ_ONLY mode."
            if flag_head in _MYPY_VALUE_FLAGS and "=" not in arg:
                idx += 2
                continue
            if arg.startswith("-"):
                idx += 1
                continue

        security.resolve_path(arg, allow_root=True, check_secret=True, for_write=False)
        idx += 1
    return None


def _extract_tool_tail(argv: list[str], logical_tool: str) -> list[str]:
    if len(argv) >= 3 and argv[1] == "-m" and argv[2].lower() == logical_tool:
        return argv[3:]
    return argv[1:]


def _validate_command_policy(
    argv: list[str],
    logical_tool: str,
    security: WorkspaceSecurityPolicy,
    mode: ToolAccessMode,
) -> str | None:
    """Enforce mode-based command allowlisting; returns error message if blocked else None."""
    if logical_tool == "git":
        return _validate_git_args(argv[1:], security, mode)

    if mode != ToolAccessMode.READ_ONLY:
        return None

    if logical_tool == "pytest":
        return _validate_pytest_args(_extract_tool_tail(argv, "pytest"), security, mode)
    if logical_tool == "ruff":
        return _validate_ruff_args(_extract_tool_tail(argv, "ruff"), security, mode)
    if logical_tool == "mypy":
        return _validate_mypy_args(_extract_tool_tail(argv, "mypy"), security, mode)

    if logical_tool == "python":
        tail = argv[1:]
        if tail in (["--version"], ["-V"]):
            return None
        if len(tail) >= 2 and tail[0] == "-m":
            mod = tail[1].lower()
            if mod == "pytest":
                return _validate_pytest_args(tail[2:], security, mode)
            if mod == "ruff":
                return _validate_ruff_args(tail[2:], security, mode)
            if mod == "mypy":
                return _validate_mypy_args(tail[2:], security, mode)
        return (
            "Python execution in READ_ONLY mode is restricted to '--version' or "
            "'-m pytest|ruff|mypy'."
        )

    return f"Command '{logical_tool}' is not permitted in READ_ONLY mode."


def _is_verification_command(argv: list[str], logical_tool: str) -> bool:
    if logical_tool in {"pytest", "ruff", "mypy", "test_main"}:
        return True
    if logical_tool == "python" and len(argv) >= 3 and argv[1] == "-m":
        return argv[2].lower() in _VERIFICATION_PYTHON_MODULES
    if logical_tool == "cargo" and any(arg in {"test", "check", "clippy"} for arg in argv[1:3]):
        return True
    if logical_tool == "npm":
        if "test" in argv[1:3]:
            return True
        if len(argv) >= 3 and argv[1] == "run" and argv[2] in {"test", "lint", "typecheck"}:
            return True
    return False


async def execute_run_command(
    security: WorkspaceSecurityPolicy,
    arguments: dict[str, Any],
    mode: ToolAccessMode,
) -> ToolResult:
    """Execute a workspace-confined, allowlisted command via ExecutionSandbox (shell=False)."""
    raw_command = arguments.get("command")
    raw_cwd = arguments.get("cwd", ".")
    raw_timeout = arguments.get("timeout")

    if not isinstance(raw_command, (str, list)) or (
        isinstance(raw_command, list) and not all(isinstance(item, str) for item in raw_command)
    ):
        return ToolResult(
            tool_name="run_command",
            success=False,
            output="",
            error="Argument 'command' must be a string or list of strings.",
            metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
        )

    if raw_cwd is not None and not isinstance(raw_cwd, str):
        return ToolResult(
            tool_name="run_command",
            success=False,
            output="",
            error="Argument 'cwd' must be a string.",
            metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
        )

    effective_timeout: float | None = None
    if raw_timeout is not None:
        if (
            isinstance(raw_timeout, bool)
            or not isinstance(raw_timeout, (int, float))
            or math.isnan(raw_timeout)
            or math.isinf(raw_timeout)
            or raw_timeout <= 0
        ):
            return ToolResult(
                tool_name="run_command",
                success=False,
                output="",
                error="Argument 'timeout' must be a positive number.",
                metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
            )
        effective_timeout = max(_MIN_TIMEOUT_SECONDS, min(float(raw_timeout), _MAX_TIMEOUT_SECONDS))

    if isinstance(raw_command, str):
        bad_op = _find_unquoted_shell_operator(raw_command)
        if bad_op is not None:
            return ToolResult(
                tool_name="run_command",
                success=False,
                output="",
                error=f"Shell control operator {bad_op} is blocked outside quotes.",
                metadata={"error_code": ToolErrorCode.COMMAND_BLOCKED.value},
            )

    try:
        parsed_argv = security.sandbox.validate_command(raw_command)
    except SandboxViolationError as exc:
        return ToolResult(
            tool_name="run_command",
            success=False,
            output="",
            error=security.scrub_text(str(exc)),
            metadata={"error_code": ToolErrorCode.COMMAND_BLOCKED.value},
        )

    normalized_argv, logical_tool = _normalize_command_args(parsed_argv)
    policy_error = _validate_command_policy(normalized_argv, logical_tool, security, mode)
    if policy_error is not None:
        return ToolResult(
            tool_name="run_command",
            success=False,
            output="",
            error=policy_error,
            metadata={
                "error_code": ToolErrorCode.COMMAND_BLOCKED.value,
                "mode": mode.value,
            },
        )

    resolved_cwd = security.resolve_path(
        raw_cwd if raw_cwd is not None else ".",
        allow_root=True,
        check_secret=False,
        for_write=False,
    )
    if not resolved_cwd.exists() or not resolved_cwd.is_dir():
        return ToolResult(
            tool_name="run_command",
            success=False,
            output="",
            error=f"Working directory does not exist or is not a directory: '{raw_cwd}'.",
            metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS.value},
        )

    is_verification = _is_verification_command(normalized_argv, logical_tool)
    raw_result = await security.sandbox.execute_sandboxed_command(
        normalized_argv,
        cwd=resolved_cwd,
        timeout=effective_timeout,
    )

    stdout = security.scrub_text(str(raw_result.get("stdout", "")))
    stderr = security.scrub_text(str(raw_result.get("stderr", "")))
    returncode = int(raw_result.get("returncode", -1))
    timed_out = bool(raw_result.get("timed_out", False))
    duration = float(raw_result.get("duration_seconds", 0.0))

    combined_output = stdout
    if stderr:
        combined_output = f"{stdout}\n[stderr]\n{stderr}".strip() if stdout else stderr

    rel_cwd = security.relative_posix(resolved_cwd)
    metadata: dict[str, Any] = {
        "returncode": returncode,
        "stdout": stdout,
        "stderr": stderr,
        "timed_out": timed_out,
        "duration_seconds": duration,
        "cwd": rel_cwd,
        "argv": normalized_argv,
    }

    if timed_out:
        metadata["error_code"] = ToolErrorCode.COMMAND_TIMEOUT.value
        return ToolResult(
            tool_name="run_command",
            success=False,
            output=combined_output,
            error=stderr or "Command timed out.",
            metadata=metadata,
            is_verification=is_verification,
        )

    if returncode != 0:
        metadata["error_code"] = ToolErrorCode.EXECUTION_ERROR.value
        return ToolResult(
            tool_name="run_command",
            success=False,
            output=combined_output,
            error=stderr or f"Command exited with non-zero status {returncode}.",
            metadata=metadata,
            is_verification=is_verification,
        )

    return ToolResult(
        tool_name="run_command",
        success=True,
        output=combined_output,
        metadata=metadata,
        is_verification=is_verification,
    )


def build_command_specs(security: WorkspaceSecurityPolicy) -> list[ToolSpec]:
    """Construct the ToolSpec definition for run_command."""

    async def _run_command_handler(arguments: dict[str, Any], mode: ToolAccessMode) -> ToolResult:
        return await execute_run_command(security, arguments, mode)

    return [
        ToolSpec(
            name="run_command",
            description=(
                "Run an allowlisted command safely inside the workspace without a shell "
                "(supports verification tools like pytest, ruff, mypy, and git)."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": (
                            "Allowlisted command line to execute without shell expansion."
                        ),
                    },
                    "cwd": {
                        "type": "string",
                        "default": ".",
                        "description": "Working directory inside the workspace.",
                    },
                    "timeout": {
                        "type": "number",
                        "minimum": _MIN_TIMEOUT_SECONDS,
                        "maximum": _MAX_TIMEOUT_SECONDS,
                        "description": "Optional timeout in seconds (clamped between 1 and 300).",
                    },
                },
                "required": ["command"],
                "additionalProperties": False,
            },
            allowed_modes=frozenset({ToolAccessMode.READ_ONLY, ToolAccessMode.SURGICAL}),
            is_mutating=False,
            handler=_run_command_handler,
        ),
    ]
