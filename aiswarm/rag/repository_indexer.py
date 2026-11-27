"""Repository Indexer."""

from __future__ import annotations

import ast
import fnmatch
import hashlib
from pathlib import Path
from typing import Any

import structlog

from aiswarm.security.redaction import scrub

try:
    import pathspec

    _HAS_PATHSPEC = True
except ImportError:
    pathspec = None
    _HAS_PATHSPEC = False

logger = structlog.get_logger(__name__)

_SKIP_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    "dist",
    "build",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    ".coverage",
    "htmlcov",
    ".idea",
    ".vscode",
    ".tox",
    ".nox",
    ".eggs",
    "storage",
    ".ssh",
    ".aws",
    ".gemini",
    ".agents",
}

# Sensitive credential, key, and environment files strictly excluded from RAG indexing
_SKIP_SECRET_FILES = {
    ".env",
    ".env.local",
    ".env.development",
    ".env.production",
    ".env.staging",
    ".env.test",
    ".env.example",
    "id_rsa",
    "id_ed25519",
    "credentials.json",
    "service_account.json",
    "secrets.json",
    "audit.jsonl",
}

_SECRET_EXTENSIONS = {
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".pkcs12",
    ".crt",
    ".cer",
    ".der",
    ".keystore",
    ".jks",
}

_SSH_KEY_PREFIXES = (
    "id_rsa",
    "id_ed25519",
    "id_dsa",
    "id_ecdsa",
)

_SECRET_CONFIG_EXTENSIONS = {
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".xml",
    ".cfg",
    ".txt",
    "",
}

_SOURCE_EXTENSIONS = {
    ".py",
    ".ts",
    ".js",
    ".cpp",
    ".c",
    ".rs",
    ".go",
    ".java",
    ".h",
    ".hpp",
    ".md",
    ".yaml",
    ".yml",
    ".json",
    ".toml",
    ".ini",
    ".xml",
    ".cfg",
    ".txt",
}


def is_secret_file(path: Path) -> bool:
    """Determine if a file matches sensitive credential, secret, or cryptographic key patterns."""
    name_lower = path.name.lower()
    suffix_lower = path.suffix.lower()

    # 1. Environment files (.env*)
    if name_lower.startswith(".env") or suffix_lower == ".env":
        return True

    # 2. Credential files (*credentials*)
    if "credentials" in name_lower:
        return True

    # 3. Service account files (service_account*)
    if "service_account" in name_lower:
        return True

    # 4. Secrets configuration files (*secrets*, *secret*)
    if (
        name_lower.startswith("secrets")
        or name_lower.startswith("secret.")
        or name_lower in _SKIP_SECRET_FILES
    ):
        return True
    if (
        any(kw in name_lower for kw in ("secrets", "secret"))
        and suffix_lower in _SECRET_CONFIG_EXTENSIONS
    ):
        return True

    # 5. Certificates and private keys (*.pem, *.key, *.p12, *.pfx, etc.)
    if suffix_lower in _SECRET_EXTENSIONS:
        return True
    if any(
        ext in name_lower
        for ext in (".key", ".pem", ".p12", ".pfx", ".pkcs12", ".keystore", ".jks")
    ):
        return True

    # 6. SSH keys (id_rsa*, id_ed25519*, id_dsa*, id_ecdsa*)
    if any(name_lower.startswith(prefix) for prefix in _SSH_KEY_PREFIXES):
        return True

    # 7. Audit, netrc, htpasswd files
    if name_lower in {"audit.jsonl", ".netrc", ".htpasswd"}:
        return True

    return False


class GitIgnoreMatcher:
    """Manages root and nested .gitignore rules using pathspec with fnmatch fallback."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.specs: list[tuple[str, Any]] = []
        self._fallback_rules: list[tuple[str, list[str]]] = []
        self._load()

    def _load(self) -> None:
        if not self.root.exists():
            return

        # Find and compile all .gitignore files in repository tree
        for gi in self.root.rglob(".gitignore"):
            if any(part in _SKIP_DIRS for part in gi.parts):
                continue
            if not gi.is_file():
                continue
            try:
                raw_lines = gi.read_text(encoding="utf-8", errors="replace").splitlines()
                rel_dir = gi.parent.resolve().relative_to(self.root).as_posix()
                if rel_dir == ".":
                    rel_dir = ""

                if _HAS_PATHSPEC and pathspec is not None:
                    spec = pathspec.GitIgnoreSpec.from_lines(raw_lines)
                    self.specs.append((rel_dir, spec))
                else:
                    valid_rules = [
                        line.strip()
                        for line in raw_lines
                        if line.strip() and not line.strip().startswith("#")
                    ]
                    self._fallback_rules.append((rel_dir, valid_rules))
            except Exception as exc:
                logger.warning("indexer.gitignore_read_failed", path=str(gi), error=str(exc))

        # Check git local exclude file (.git/info/exclude)
        git_exclude = self.root / ".git" / "info" / "exclude"
        if git_exclude.is_file():
            try:
                raw_lines = git_exclude.read_text(encoding="utf-8", errors="replace").splitlines()
                if _HAS_PATHSPEC and pathspec is not None:
                    self.specs.append(("", pathspec.GitIgnoreSpec.from_lines(raw_lines)))
                else:
                    valid_rules = [
                        line.strip()
                        for line in raw_lines
                        if line.strip() and not line.strip().startswith("#")
                    ]
                    self._fallback_rules.append(("", valid_rules))
            except Exception:
                pass

        # Sort specs descending by directory prefix length so deeper rules match first
        self.specs.sort(key=lambda s: len(s[0]), reverse=True)
        self._fallback_rules.sort(key=lambda s: len(s[0]), reverse=True)

    def is_ignored(self, path: Path) -> bool:
        """Return True if path matches any .gitignore pattern."""
        try:
            rel_posix = path.resolve().relative_to(self.root).as_posix()
        except (ValueError, RuntimeError):
            return False

        if _HAS_PATHSPEC and pathspec is not None:
            for prefix, spec in self.specs:
                if not prefix:
                    if spec.match_file(rel_posix):
                        return True
                elif rel_posix == prefix or rel_posix.startswith(prefix + "/"):
                    sub_rel = rel_posix[len(prefix) + 1 :]
                    if spec.match_file(sub_rel):
                        return True
            return False
        else:
            for prefix, rules in self._fallback_rules:
                test_path = (
                    rel_posix
                    if not prefix
                    else (
                        rel_posix[len(prefix) + 1 :]
                        if rel_posix.startswith(prefix + "/")
                        else rel_posix
                    )
                )
                for rule in rules:
                    clean_rule = rule.strip("/")
                    if (
                        fnmatch.fnmatch(test_path, clean_rule)
                        or fnmatch.fnmatch(test_path, f"{clean_rule}/*")
                        or fnmatch.fnmatch(test_path, f"{clean_rule}/**")
                        or fnmatch.fnmatch(path.name, clean_rule)
                    ):
                        return True
            return False


class RepositoryIndexer:
    """
    Indexes an entire repository into the RAG retriever.
    """

    def __init__(self, repo_root: str = ".", retriever: Any = None) -> None:
        self._root = Path(repo_root)
        self._retriever = retriever
        self._indexed: dict[str, str] = {}  # path → content hash

    async def index_all(self) -> int:
        """
        Walk and index all source files. Returns count of files indexed.
        Excludes sensitive files like .env and credentials, respects .gitignore,
        and scrubs secrets from file content before indexing.
        """
        count = 0
        gitignore = GitIgnoreMatcher(self._root)

        for path in self._root.rglob("*"):
            if any(part in _SKIP_DIRS for part in path.parts):
                continue

            # Prevent symlink escapes outside repository root
            try:
                resolved = path.resolve()
                if not resolved.is_relative_to(self._root.resolve()):
                    continue
            except (ValueError, RuntimeError, OSError):
                continue

            # Exclude secret files, credentials, and keys
            if is_secret_file(path):
                continue

            # Honor .gitignore
            if gitignore.is_ignored(path):
                continue

            if not path.is_file() or path.suffix not in _SOURCE_EXTENSIONS:
                continue

            try:
                # Defensive size limit (skip files > 2MB)
                if path.stat().st_size > 2_000_000:
                    continue

                content = path.read_text(encoding="utf-8", errors="replace")
                if "\x00" in content:
                    continue  # Skip binary files

                file_hash = hashlib.md5(content.encode(), usedforsecurity=False).hexdigest()
                rel = path.relative_to(self._root).as_posix()

                if self._indexed.get(rel) == file_hash:
                    continue  # Skip unchanged files

                sanitized_content = scrub(content)

                if self._retriever:
                    self._retriever.index_file(rel, sanitized_content)
                self._indexed[rel] = file_hash
                count += 1
            except OSError:
                continue

        logger.info("indexer.complete", files_indexed=count)
        return count

    def extract_symbols(self, path: str) -> list[str]:
        """Extract top-level symbol names from a Python file."""
        full = self._root / path
        if not full.exists() or full.suffix != ".py":
            return []
        try:
            tree = ast.parse(full.read_text(encoding="utf-8"))
            return [
                node.name
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            ]
        except SyntaxError:
            return []
