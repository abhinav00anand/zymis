"""Unit tests for RepositoryIndexer security, gitignore handling, secret exclusions, and content redaction."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock
import pytest

from aiswarm.rag.repository_indexer import GitIgnoreMatcher, RepositoryIndexer, is_secret_file


@pytest.fixture
def mock_retriever():
    retriever = MagicMock()
    retriever.index_file = MagicMock()
    return retriever


def test_is_secret_file_exhaustive():
    """Verify is_secret_file identifies all sensitive filenames and extensions."""
    secrets = [
        Path(".env"),
        Path(".env.local"),
        Path(".env.production"),
        Path(".env.development"),
        Path(".env.staging"),
        Path(".env.custom"),
        Path("sub/.env"),
        Path("server.key"),
        Path("private.pem"),
        Path("cert.p12"),
        Path("keystore.pfx"),
        Path("cert.crt"),
        Path("id_rsa"),
        Path("id_rsa.pub"),
        Path("id_ed25519"),
        Path("id_dsa"),
        Path("id_ecdsa"),
        Path("service_account.json"),
        Path("service_account_prod.json"),
        Path("credentials.json"),
        Path("credentials.yaml"),
        Path("credentials.toml"),
        Path("aws_credentials.json"),
        Path("my_credentials.txt"),
        Path("secrets.json"),
        Path("secrets.yaml"),
        Path("secrets.toml"),
        Path("jwt_secret.json"),
        Path("db_secret.yaml"),
        Path("app_secret.toml"),
        Path("custom_secret.ini"),
        Path("private.key.txt"),
        Path("audit.jsonl"),
        Path(".netrc"),
        Path(".htpasswd"),
    ]
    for path in secrets:
        assert is_secret_file(path) is True, f"Expected {path} to be recognized as secret file"

    non_secrets = [
        Path("main.py"),
        Path("utils.ts"),
        Path("test_secret_redactor.py"),
        Path("readme.md"),
        Path("config.json"),
        Path("settings.yaml"),
        Path("styles.css"),
    ]
    for path in non_secrets:
        assert is_secret_file(path) is False, f"Expected {path} NOT to be recognized as secret file"


@pytest.mark.asyncio
async def test_indexer_respects_gitignore(tmp_path, mock_retriever):
    """Files matching .gitignore patterns must not be indexed."""
    gitignore = tmp_path / ".gitignore"
    gitignore.write_text("ignored_dir/\n*.log\nlocal_secret.py\n", encoding="utf-8")

    (tmp_path / "ignored_dir").mkdir()
    (tmp_path / "ignored_dir" / "module.py").write_text("print('ignored')", encoding="utf-8")
    (tmp_path / "debug.log").write_text("log data", encoding="utf-8")
    (tmp_path / "local_secret.py").write_text("SECRET=1", encoding="utf-8")
    (tmp_path / "app.py").write_text("print('valid')", encoding="utf-8")

    indexer = RepositoryIndexer(repo_root=str(tmp_path), retriever=mock_retriever)
    count = await indexer.index_all()

    indexed_paths = [call.args[0] for call in mock_retriever.index_file.call_args_list]
    assert "app.py" in indexed_paths
    assert not any("ignored_dir" in p for p in indexed_paths)
    assert not any(p.endswith(".log") for p in indexed_paths)
    assert "local_secret.py" not in indexed_paths
    assert count == 1


@pytest.mark.asyncio
async def test_nested_gitignore_honored(tmp_path, mock_retriever):
    """Subdirectory .gitignore files must be respected for paths within that directory."""
    root_gi = tmp_path / ".gitignore"
    root_gi.write_text("*.tmp\n", encoding="utf-8")

    sub_dir = tmp_path / "packages" / "frontend"
    sub_dir.mkdir(parents=True)
    sub_gi = sub_dir / ".gitignore"
    sub_gi.write_text("bundle.js\ndist/\n", encoding="utf-8")

    (sub_dir / "dist").mkdir()
    (sub_dir / "dist" / "main.js").write_text("dist code", encoding="utf-8")
    (sub_dir / "bundle.js").write_text("bundle code", encoding="utf-8")
    (sub_dir / "index.ts").write_text("console.log('hello')", encoding="utf-8")
    (tmp_path / "temp.tmp").write_text("temp", encoding="utf-8")
    (tmp_path / "backend.py").write_text("print('backend')", encoding="utf-8")

    indexer = RepositoryIndexer(repo_root=str(tmp_path), retriever=mock_retriever)
    count = await indexer.index_all()

    indexed_paths = [call.args[0] for call in mock_retriever.index_file.call_args_list]
    assert "packages/frontend/index.ts" in indexed_paths
    assert "backend.py" in indexed_paths
    assert "temp.tmp" not in indexed_paths
    assert "packages/frontend/bundle.js" not in indexed_paths
    assert not any("dist" in p for p in indexed_paths)
    assert count == 2


@pytest.mark.asyncio
async def test_indexer_excludes_secret_files_and_extensions(tmp_path, mock_retriever):
    """Sensitive credential files, extensions, and patterns must be excluded from indexing."""
    sensitive_files = [
        ".env",
        ".env.local",
        ".env.production",
        ".env.custom",
        "private_key.pem",
        "server.key",
        "id_rsa",
        "id_rsa.pub",
        "id_ed25519",
        "id_dsa",
        "id_ecdsa",
        "cert.p12",
        "keystore.pfx",
        "service_account.json",
        "service_account_prod.json",
        "gcp_credentials.json",
        "my_credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.toml",
        "audit.jsonl",
    ]
    for filename in sensitive_files:
        (tmp_path / filename).write_text("sensitive_data_12345", encoding="utf-8")

    (tmp_path / "valid_code.py").write_text("def hello(): return 'world'", encoding="utf-8")

    indexer = RepositoryIndexer(repo_root=str(tmp_path), retriever=mock_retriever)
    count = await indexer.index_all()

    indexed_paths = [call.args[0] for call in mock_retriever.index_file.call_args_list]
    assert indexed_paths == ["valid_code.py"]
    assert count == 1


@pytest.mark.asyncio
async def test_indexer_scrubs_content_tokens(tmp_path, mock_retriever):
    """Source files containing API keys/tokens must have them scrubbed before index_file()."""
    code_with_secrets = (
        'OPENAI_API_KEY = "sk-mock-openai-token-1234567890abcdef1234567890"\n'
        'ANTHROPIC_KEY = "sk-ant-mock-anthropic-token-1234567890abcdef"\n'
        'AWS_KEY = "AKIAIOSFODNN7EXAMPLE"\n'
        'AWS_STS_KEY = "ASIAIOSFODNN7EXAMPLE"\n'
        'AWS_SEC = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"\n'
        'BEARER_AUTH = "Authorization: Bearer my_secret_token_1234567890"\n'
        'JSON_CREDS = \'{"api_key": "1234567890123456", "password": "unhashed_password_1234567890"}\'\n'
        'PEM_KEY = """-----BEGIN RSA PRIVATE KEY-----\n'
        "MIIEowIBAAKCAQEA0mockkey1234567890\n"
        '-----END RSA PRIVATE KEY-----"""\n'
        "def run(): pass\n"
    )
    (tmp_path / "app.py").write_text(code_with_secrets, encoding="utf-8")

    indexer = RepositoryIndexer(repo_root=str(tmp_path), retriever=mock_retriever)
    await indexer.index_all()

    mock_retriever.index_file.assert_called_once()
    path_arg, content_arg = mock_retriever.index_file.call_args.args

    assert path_arg == "app.py"
    assert "sk-mock-openai" not in content_arg
    assert "sk-ant-mock" not in content_arg
    assert "AKIAIOSFODNN7EXAMPLE" not in content_arg
    assert "ASIAIOSFODNN7EXAMPLE" not in content_arg
    assert "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY" not in content_arg
    assert "my_secret_token_1234567890" not in content_arg
    assert "1234567890123456" not in content_arg
    assert "unhashed_password_1234567890" not in content_arg
    assert "MIIEowIBAAKCAQEA0mockkey1234567890" not in content_arg
    assert "***OPENAI_KEY***" in content_arg
    assert "***ANTHROPIC_KEY***" in content_arg
    assert "***AWS_KEY***" in content_arg
    assert "***PRIVATE_KEY_BLOCK***" in content_arg
    assert "***REDACTED***" in content_arg
    assert "def run(): pass" in content_arg


@pytest.mark.asyncio
async def test_indexer_skips_unchanged_files(tmp_path, mock_retriever):
    """Files whose content hash has not changed should not be re-indexed."""
    test_file = tmp_path / "test.py"
    test_file.write_text("x = 1", encoding="utf-8")

    indexer = RepositoryIndexer(repo_root=str(tmp_path), retriever=mock_retriever)
    count1 = await indexer.index_all()
    count2 = await indexer.index_all()

    assert count1 == 1
    assert count2 == 0
    assert mock_retriever.index_file.call_count == 1

    # Modify file and verify re-indexed
    test_file.write_text("x = 2", encoding="utf-8")
    count3 = await indexer.index_all()
    assert count3 == 1
    assert mock_retriever.index_file.call_count == 2


@pytest.mark.asyncio
async def test_indexer_symlink_escape_prevented(tmp_path, mock_retriever):
    """Symlinks that point outside the repository root must be excluded."""
    external_dir = tmp_path / "outside_repo"
    external_dir.mkdir()
    secret_target = external_dir / "external_secret.py"
    secret_target.write_text("EXTERNAL_DATA = True", encoding="utf-8")

    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    (repo_root / "internal.py").write_text("x = 1", encoding="utf-8")

    link_path = repo_root / "symlink_escape.py"
    try:
        os.symlink(str(secret_target), str(link_path))
    except (OSError, NotImplementedError):
        # Skip if symlink creation is not permitted on this Windows system
        pytest.skip("Symlink creation not permitted in this environment")

    indexer = RepositoryIndexer(repo_root=str(repo_root), retriever=mock_retriever)
    count = await indexer.index_all()

    indexed_paths = [call.args[0] for call in mock_retriever.index_file.call_args_list]
    assert indexed_paths == ["internal.py"]
    assert count == 1


@pytest.mark.asyncio
async def test_indexer_normalizes_posix_paths(tmp_path, mock_retriever):
    """Relative paths passed to retriever must always be normalized with POSIX slashes."""
    nested = tmp_path / "nested" / "deep"
    nested.mkdir(parents=True)
    (nested / "module.py").write_text("print('hello')", encoding="utf-8")

    indexer = RepositoryIndexer(repo_root=str(tmp_path), retriever=mock_retriever)
    await indexer.index_all()

    call_args = mock_retriever.index_file.call_args_list
    assert len(call_args) == 1
    path_arg = call_args[0].args[0]
    assert path_arg == "nested/deep/module.py"
    assert "\\" not in path_arg


@pytest.mark.asyncio
async def test_singular_secret_config_files_and_double_extensions(tmp_path, mock_retriever):
    """Singular secret config files and double extension key files must be excluded."""
    secret_files = [
        "jwt_secret.json",
        "db_secret.yaml",
        "app_secret.toml",
        "service_secret.ini",
        "private.key.txt",
        "client.pem.bak",
        "server.p12.old",
    ]
    for name in secret_files:
        (tmp_path / name).write_text("secret_value = 123", encoding="utf-8")

    (tmp_path / "valid_file.py").write_text("print('hello')", encoding="utf-8")

    indexer = RepositoryIndexer(repo_root=str(tmp_path), retriever=mock_retriever)
    count = await indexer.index_all()

    indexed_paths = [call.args[0] for call in mock_retriever.index_file.call_args_list]
    assert indexed_paths == ["valid_file.py"]
    assert count == 1


def test_fallback_gitignore_directory_patterns(tmp_path, monkeypatch):
    """Ensure directory patterns in gitignore match nested files in fnmatch fallback mode."""
    monkeypatch.setattr("aiswarm.rag.repository_indexer._HAS_PATHSPEC", False)
    gi = tmp_path / ".gitignore"
    gi.write_text("build/\nignored_folder/\n*.log\n", encoding="utf-8")

    matcher = GitIgnoreMatcher(tmp_path)
    assert matcher.is_ignored(tmp_path / "build" / "output.js") is True
    assert matcher.is_ignored(tmp_path / "build" / "sub" / "output.js") is True
    assert matcher.is_ignored(tmp_path / "ignored_folder" / "code.py") is True
    assert matcher.is_ignored(tmp_path / "app.log") is True
    assert matcher.is_ignored(tmp_path / "src" / "app.py") is False
