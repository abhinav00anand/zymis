"""Workspace confinement, secret blocking, redaction, and audit policy for native tools."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from aiswarm.rag.repository_indexer import _SKIP_DIRS, GitIgnoreMatcher, is_secret_file
from aiswarm.security.audit import AuditLedger, EventType, get_audit_ledger
from aiswarm.security.redaction import RedactionRule, SecretRedactor
from aiswarm.security.sandbox import ExecutionSandbox, SandboxViolationError, scrub_secrets
from aiswarm.tools.base import ToolErrorCode
from aiswarm.utils.compat_log import get_logger

logger = get_logger(__name__)

_SENSITIVE_DIRS: frozenset[str] = frozenset({".ssh", ".aws", ".gnupg"})
_SKIP_DIRS_LOWER: frozenset[str] = frozenset(item.lower() for item in _SKIP_DIRS)
_EXTRA_SECRET_FILENAMES: frozenset[str] = frozenset({".npmrc", ".pypirc", ".git-credentials"})
_GIT_SECRET_PATHS: frozenset[str] = frozenset({".git/config", ".git/credentials"})
_EXTRA_REDACTION_RULES: list[RedactionRule] = [
    RedactionRule(
        name="env_assignment_inline",
        pattern=re.compile(
            r"(?<![A-Za-z0-9_])([A-Z][A-Z0-9_]*_(?:KEY|SECRET|TOKEN|PASSWORD|PASSWD|PWD))\s*=\s*"
            r"(?:['\"](?!\*\*\*)([^'\"\r\n]{4,})['\"]|"
            r"(?!\*\*\*|['\"]|(?:None|null|true|false|True|False)(?:[\s'\",;)}\]\r\n]|$))"
            r"((?:(?!\\[nr])[^\s'\"\r\n]){4,}))"
        ),
        replacement=r"\1=***REDACTED***",
    ),
    RedactionRule(
        name="short_named_secret",
        pattern=re.compile(
            r"(?i)(?<![A-Za-z0-9_])[\"']?(api[_-]?key|secret[_-]?key|access[_-]?key|"
            r"auth[_-]?token|access[_-]?token|password|passwd)[\"']?\s*[=:]\s*"
            r"(?:['\"](?!\*\*\*)([^'\"\r\n]{4,})['\"]|"
            r"(?!\*\*\*|['\"]|(?:None|null|true|false|str|int|bool)(?:[\s'\",;)}\]\r\n]|$))"
            r"((?:(?!\\[nr])[^\s'\",;)}\]\r\n]){4,}))"
        ),
        replacement=r"\1=***REDACTED***",
    ),
]
_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


class ToolSecurityError(PermissionError):
    """Base security exception raised when a tool operation violates workspace policy."""

    def __init__(
        self,
        message: str,
        *,
        code: str = ToolErrorCode.PERMISSION_DENIED.value,
    ) -> None:
        self.code = code
        self.error_code = code
        super().__init__(message)


class PathConfinementError(ToolSecurityError):
    """Raised when a path escapes or attempts to bypass workspace confinement."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code=ToolErrorCode.PATH_CONFINEMENT_ERROR.value)


class SecretAccessError(ToolSecurityError):
    """Raised when a tool targets a credential, key, or environment secret file."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code=ToolErrorCode.SECRET_FILE_BLOCKED.value)


def _is_junction_or_symlink(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        is_junction = getattr(path, "is_junction", None)
        return bool(is_junction()) if callable(is_junction) else False
    except OSError:
        return False


class WorkspaceSecurityPolicy:
    """Enforces workspace path confinement, secret filtering, redaction, and audit logging."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        sandbox: ExecutionSandbox | None = None,
        redactor: SecretRedactor | None = None,
        audit_ledger: AuditLedger | None = None,
        enable_audit: bool = True,
        scrub_output: bool = True,
        block_secret_files: bool = True,
        actor: str = "native_tools",
    ) -> None:
        root_input = Path(workspace_root)
        if root_input.exists() and not root_input.is_dir():
            raise ValueError(f"workspace_root must be a directory: {workspace_root}")
        self.workspace_root: Path = root_input.resolve()
        self.sandbox: ExecutionSandbox = sandbox or ExecutionSandbox(
            workspace_dir=self.workspace_root
        )
        self.redactor: SecretRedactor = redactor or SecretRedactor(
            extra_rules=_EXTRA_REDACTION_RULES
        )
        self._audit_ledger: AuditLedger | None = audit_ledger
        self.enable_audit: bool = enable_audit
        self.scrub_output: bool = scrub_output
        self.block_secret_files: bool = block_secret_files
        self.actor: str = actor

    def resolve_path(
        self,
        raw_path: str | Path,
        *,
        allow_root: bool = False,
        check_secret: bool = True,
        for_write: bool = False,
    ) -> Path:
        """Resolve a workspace-relative or internal absolute path with strict confinement."""
        if not isinstance(raw_path, (str, Path)):
            raise PathConfinementError("Path must be a string or Path.")

        raw_str = str(raw_path)
        if "\x00" in raw_str:
            raise PathConfinementError("Null byte in path is not allowed.")

        stripped = raw_str.strip()
        if not stripped:
            if allow_root:
                return self.workspace_root
            raise PathConfinementError("Path must not be empty.")

        if stripped == "." and allow_root:
            return self.workspace_root

        if raw_str.startswith(("\\\\?\\", "\\\\.\\", "//?/", "//./")):
            raise PathConfinementError(f"Extended or device path prefix is blocked: '{raw_str}'.")

        if raw_str.startswith(("\\\\", "//")):
            ws_str = str(self.workspace_root)
            ws_is_unc = ws_str.startswith("\\\\")
            raw_drive = Path(raw_str).drive.lower()
            ws_drive = self.workspace_root.drive.lower()
            if not (ws_is_unc and raw_drive and raw_drive == ws_drive):
                raise PathConfinementError(f"UNC path outside workspace is blocked: '{raw_str}'.")

        raw = Path(raw_str)
        if raw.drive and not raw.is_absolute():
            raise PathConfinementError(f"Drive-relative path is blocked: '{raw_str}'.")

        if os.name == "nt" and raw_str.startswith(("/", "\\")) and not raw.is_absolute():
            raise PathConfinementError(
                f"Root-anchored path without workspace drive is blocked: '{raw_str}'."
            )

        if raw.is_absolute():
            if os.name == "nt" and raw.drive.lower() != self.workspace_root.drive.lower():
                raise PathConfinementError(
                    f"Path '{raw_str}' is on a different drive than workspace."
                )
            candidate = raw
            parts_to_validate = raw.parts[1:] if raw.anchor else raw.parts
        else:
            candidate = self.workspace_root / raw
            parts_to_validate = raw.parts

        if os.name == "nt":
            self._validate_windows_components(parts_to_validate, raw_str)

        self._check_ancestor_reparse_points(candidate)

        try:
            resolved = candidate.resolve()
        except OSError as exc:
            raise PathConfinementError(f"Failed to resolve path '{raw_str}': {exc}") from exc

        if not resolved.is_relative_to(self.workspace_root):
            raise PathConfinementError(
                f"Path '{raw_str}' escapes workspace root '{self.workspace_root}'."
            )

        if not allow_root and resolved == self.workspace_root:
            raise PathConfinementError("Target path cannot be the workspace root itself.")

        try:
            self.sandbox.validate_path_in_workspace(resolved)
        except SandboxViolationError as exc:
            raise PathConfinementError(str(exc)) from exc

        if for_write and self._targets_git_internals(candidate, resolved):
            raise PathConfinementError(
                f"Writing inside '.git/' directory is prohibited: '{raw_str}'."
            )

        if check_secret and self.block_secret_files:
            if self.is_secret_path(candidate) or self.is_secret_path(resolved):
                raise SecretAccessError(
                    f"Access to secret or credential file '{raw_str}' is blocked."
                )

        return resolved

    def _validate_windows_components(self, parts: tuple[str, ...], raw_str: str) -> None:
        for part in parts:
            if part in ("", ".", ".."):
                continue
            if ":" in part:
                raise PathConfinementError(
                    f"NTFS alternate data stream ':' is blocked in '{raw_str}'."
                )
            if part.endswith((" ", ".")):
                raise PathConfinementError(
                    f"Trailing space or dot is blocked in Windows path component '{part}'."
                )
            stem = part.split(".", 1)[0].upper()
            if stem in _WINDOWS_RESERVED_NAMES:
                raise PathConfinementError(f"Reserved Windows device name '{part}' is blocked.")

    def _check_ancestor_reparse_points(self, candidate: Path) -> None:
        """Verify existing symlinks or junctions along candidate do not escape workspace."""
        for ancestor in (candidate, *candidate.parents):
            if ancestor == self.workspace_root:
                break
            if not ancestor.is_relative_to(self.workspace_root):
                break
            if _is_junction_or_symlink(ancestor):
                try:
                    target = ancestor.resolve()
                except OSError as exc:
                    raise PathConfinementError(
                        f"Unresolvable symlink or junction at '{ancestor}': {exc}"
                    ) from exc
                if not target.is_relative_to(self.workspace_root):
                    raise PathConfinementError(
                        f"Symlink or junction '{ancestor}' points outside workspace."
                    )

    def _targets_git_internals(self, candidate: Path, resolved: Path) -> bool:
        for check_path in (candidate, resolved):
            try:
                rel = check_path.relative_to(self.workspace_root)
            except ValueError:
                continue
            if any(part.lower() == ".git" for part in rel.parts):
                return True
        return False

    def relative_posix(self, resolved_path: Path) -> str:
        """Return workspace-relative POSIX path, or '.' for the workspace root."""
        resolved = resolved_path.resolve()
        rel = resolved.relative_to(self.workspace_root).as_posix()
        return rel or "."

    def is_secret_path(self, path: Path) -> bool:
        """Return True if path points to a credential, key, or sensitive config file."""
        if is_secret_file(path):
            return True

        name_lower = path.name.lower()
        if name_lower in _EXTRA_SECRET_FILENAMES:
            return True

        if path.is_relative_to(self.workspace_root):
            rel = path.relative_to(self.workspace_root)
            rel_parts_lower = [part.lower() for part in rel.parts]
            rel_posix = rel.as_posix().lower()
        else:
            rel_parts_lower = [part.lower() for part in path.parts]
            rel_posix = path.as_posix().lower()

        if any(part in _SENSITIVE_DIRS for part in rel_parts_lower):
            return True

        if rel_posix in _GIT_SECRET_PATHS or any(
            rel_posix.endswith(f"/{gp}") for gp in _GIT_SECRET_PATHS
        ):
            return True

        return rel_posix == ".docker/config.json" or rel_posix.endswith("/.docker/config.json")

    def is_ignored(self, path: Path) -> bool:
        """Return True if path is in skip directories or matched by .gitignore rules."""
        try:
            rel = path.resolve().relative_to(self.workspace_root)
        except (ValueError, OSError):
            rel = path

        if any(part.lower() in _SKIP_DIRS_LOWER for part in rel.parts):
            return True

        matcher = GitIgnoreMatcher(self.workspace_root)
        return bool(matcher.is_ignored(path))

    def scrub_text(self, text: str) -> str:
        """Scrub secrets from text using SecretRedactor and sandbox patterns."""
        if not text or not self.scrub_output:
            return text
        return scrub_secrets(self.redactor.scrub(text))

    def scrub_metadata(self, data: Any) -> Any:
        """Recursively scrub secrets inside nested dicts, lists, and strings."""
        if isinstance(data, str):
            return self.scrub_text(data)
        if isinstance(data, dict):
            return {key: self.scrub_metadata(value) for key, value in data.items()}
        if isinstance(data, (list, tuple)):
            return [self.scrub_metadata(item) for item in data]
        return data

    async def record_audit(
        self,
        event_type: EventType | str,
        action: str,
        outcome: str,
        metadata: dict[str, Any] | None = None,
        task_id: str | None = None,
    ) -> None:
        """Record a scrubbed tool execution or security violation event to AuditLedger."""
        if not self.enable_audit:
            return

        scrubbed_meta = self.scrub_metadata(metadata or {})
        log_fn = logger.warning if event_type == EventType.POLICY_VIOLATION else logger.info
        log_fn("tools.audit", action=action, outcome=outcome, event_type=str(event_type))

        try:
            ledger = self._audit_ledger or get_audit_ledger()
            await ledger.record(
                event_type=event_type,
                actor=self.actor,
                action=action,
                outcome=outcome,
                task_id=task_id,
                metadata=scrubbed_meta,
            )
        except Exception as exc:
            logger.warning("tools.audit_record_failed", action=action, error=str(exc))
