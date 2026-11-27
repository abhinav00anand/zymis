"""Unit tests for the 5 unique developer tools and audit bug-fix regressions."""

from __future__ import annotations

from pathlib import Path

import pytest

from aiswarm.llm.adapter import LLMMessage, ToolCall
from aiswarm.llm.openai import _serialize_openai_messages
from aiswarm.tools.base import ToolAccessMode
from aiswarm.tools.registry import ToolRegistry


@pytest.mark.asyncio
async def test_unique_tools_registered(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path)
    tools = registry.list_tools()
    for name in (
        "ast_refactor_rewrite",
        "dependency_graph_analyzer",
        "diff_patch_validator",
        "sqlite_semantic_vault",
        "api_spec_introspection",
    ):
        assert name in tools


@pytest.mark.asyncio
async def test_ast_refactor_rewrite(tmp_path: Path) -> None:
    src = tmp_path / "calc.py"
    src.write_text(
        "def old_add(a, b):\n    return a + b\n\nres = old_add(1, 2)\n", encoding="utf-8"
    )

    registry = ToolRegistry(tmp_path)
    res = await registry.execute(
        "ast_refactor_rewrite",
        {"file_path": "calc.py", "target_name": "old_add", "new_name": "new_add"},
        mode=ToolAccessMode.SURGICAL,
    )
    assert res.success is True
    assert res.mutated_files == ["calc.py"]
    updated = src.read_text(encoding="utf-8")
    assert "def new_add(a, b):" in updated
    assert "new_add(1, 2)" in updated
    assert "old_add" not in updated

    # Reject invalid identifier
    bad = await registry.execute(
        "ast_refactor_rewrite",
        {"file_path": "calc.py", "target_name": "new_add", "new_name": "123_bad"},
    )
    assert bad.success is False


@pytest.mark.asyncio
async def test_dependency_graph_analyzer(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg" / "core.py").write_text("VALUE = 42\n", encoding="utf-8")
    (tmp_path / "pkg" / "service.py").write_text("from pkg.core import VALUE\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_core.py").write_text("from pkg import core\n", encoding="utf-8")

    registry = ToolRegistry(tmp_path)
    res = await registry.execute("dependency_graph_analyzer", {"target_file": "pkg/core.py"})
    assert res.success is True
    assert "pkg/service.py" in res.metadata["source_dependents"]
    assert "tests/test_core.py" in res.metadata["affected_tests"]


@pytest.mark.asyncio
async def test_diff_patch_validator_dry_run_and_apply(tmp_path: Path) -> None:
    target = tmp_path / "mod.py"
    target.write_text("def greet():\n    return 'hi'\n", encoding="utf-8")

    valid_diff = "--- a/mod.py\n+++ b/mod.py\n@@ -1,2 +1,2 @@\n def greet():\n-    return 'hi'\n+    return 'hello'\n"
    broken_diff = "--- a/mod.py\n+++ b/mod.py\n@@ -1,2 +1,2 @@\n def greet():\n-    return 'hi'\n+    return ('unclosed\n"

    registry = ToolRegistry(tmp_path)

    # Dry run does not mutate disk
    dry = await registry.execute(
        "diff_patch_validator",
        {"file_path": "mod.py", "unified_diff": valid_diff, "apply": False},
        mode=ToolAccessMode.READ_ONLY,
    )
    assert dry.success is True
    assert dry.mutated_files == []
    assert "'hi'" in target.read_text(encoding="utf-8")

    # READ_ONLY blocks apply=True
    denied = await registry.execute(
        "diff_patch_validator",
        {"file_path": "mod.py", "unified_diff": valid_diff, "apply": True},
        mode=ToolAccessMode.READ_ONLY,
    )
    assert denied.success is False

    # Broken syntax diff rejected before touching disk
    bad = await registry.execute(
        "diff_patch_validator",
        {"file_path": "mod.py", "unified_diff": broken_diff, "apply": True},
        mode=ToolAccessMode.SURGICAL,
    )
    assert bad.success is False
    assert "'hi'" in target.read_text(encoding="utf-8")

    # Valid diff applied in SURGICAL mode
    applied = await registry.execute(
        "diff_patch_validator",
        {"file_path": "mod.py", "unified_diff": valid_diff, "apply": True},
        mode=ToolAccessMode.SURGICAL,
    )
    assert applied.success is True
    assert applied.mutated_files == ["mod.py"]
    assert "'hello'" in target.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_sqlite_semantic_vault_crud(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path)

    r_set = await registry.execute(
        "sqlite_semantic_vault",
        {"action": "set", "key": "arch_note", "value": "Use SQLite WAL mode"},
    )
    assert r_set.success is True

    r_get = await registry.execute("sqlite_semantic_vault", {"action": "get", "key": "arch_note"})
    assert r_get.success is True
    assert "WAL mode" in r_get.output

    r_search = await registry.execute("sqlite_semantic_vault", {"action": "search", "query": "WAL"})
    assert r_search.success is True
    assert "arch_note" in r_search.output

    r_list = await registry.execute("sqlite_semantic_vault", {"action": "list"})
    assert r_list.success is True
    assert "arch_note" in r_list.metadata["keys"]

    r_del = await registry.execute(
        "sqlite_semantic_vault", {"action": "delete", "key": "arch_note"}
    )
    assert r_del.success is True
    assert r_del.metadata["deleted"] == 1


@pytest.mark.asyncio
async def test_api_spec_introspection_ast(tmp_path: Path) -> None:
    api_file = tmp_path / "api.py"
    api_file.write_text(
        '@app.get("/health")\nasync def health():\n    """Health check."""\n    return {"ok": True}\n\n'
        '@router.post("/items")\ndef create_item():\n    return {}\n',
        encoding="utf-8",
    )

    registry = ToolRegistry(tmp_path)
    res = await registry.execute("api_spec_introspection", {"file_path": "api.py"})
    assert res.success is True
    routes = res.metadata["routes"]
    assert len(routes) == 2
    assert routes[0]["method"] == "GET"
    assert routes[0]["path"] == "/health"
    assert routes[1]["method"] == "POST"
    assert routes[1]["path"] == "/items"


@pytest.mark.asyncio
async def test_audit_bug_regressions(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path)

    # 1. Invalid mode returns ToolResult instead of raising TypeError(error_code=...)
    bad_mode = await registry.execute("read_file", {"file_path": "x.py"}, mode="invalid_mode")
    assert bad_mode.success is False
    assert bad_mode.metadata["error_code"] == "invalid_arguments"

    # 2. fetch_url disallowed scheme returns ToolResult instead of TypeError
    bad_url = await registry.execute("fetch_url", {"url": "file:///etc/passwd"})
    assert bad_url.success is False
    assert "Disallowed URL scheme" in (bad_url.error or "")

    # 3. save_artifact blocks path traversal
    traversal = await registry.execute(
        "save_artifact", {"name": "../../escape.txt", "content": "pwned"}
    )
    assert traversal.success is False
    assert not (tmp_path / "escape.txt").exists()

    # 4. OpenAI message serialization preserves None for OpenAI and uses "" for Cloudflare
    msg = LLMMessage(
        role="assistant",
        content="",
        tool_calls=[ToolCall(id="call_1", name="codebase_search", arguments={"query": "x"})],
    )
    assert _serialize_openai_messages([msg])[0]["content"] is None
    assert _serialize_openai_messages([msg], empty_tool_content="")[0]["content"] == ""
