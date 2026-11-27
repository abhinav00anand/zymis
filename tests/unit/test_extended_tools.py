"""
Unit tests for the extended modern agent tools suite:
- code intelligence (outline, symbols, lints, codebase_search, definitions, references)
- web and browser emulation (search, fetch_url, browser_navigate/click/type/logs)
- orchestration, planning, memory, and subagent delegation (--production flag guard)
- git and safety (git_status_and_diff, git_blame, checkpoints, syntax validator, background processes)
- multimodal & sandbox (execute_python_sandbox, view_image)
"""

from __future__ import annotations

from pathlib import Path
import pytest

from aiswarm.tools.base import ToolAccessMode
from aiswarm.tools.registry import ToolRegistry


@pytest.mark.asyncio
async def test_tool_registry_lists_all_tools(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path)
    tools = registry.list_tools()
    assert len(tools) >= 30
    assert "codebase_search" in tools
    assert "get_file_outline" in tools
    assert "read_lints" in tools
    assert "web_search" in tools
    assert "browser_navigate" in tools
    assert "todo_write" in tools
    assert "spawn_subagent" in tools
    assert "create_checkpoint" in tools
    assert "execute_python_sandbox" in tools
    assert "view_image" in tools


@pytest.mark.asyncio
async def test_code_intelligence_tools(tmp_path: Path) -> None:
    test_file = tmp_path / "sample.py"
    test_file.write_text(
        "import os\n\ndef add(a, b):\n    '''Add two numbers.'''\n    return a + b\n\nclass Calculator:\n    def multiply(self, x, y):\n        return x * y\n",
        encoding="utf-8",
    )

    registry = ToolRegistry(tmp_path)

    # get_file_outline
    res = await registry.execute("get_file_outline", {"file_path": "sample.py"})
    assert res.success is True
    assert "add" in res.output
    assert "Calculator" in res.output

    # read_lints
    res_lints = await registry.execute("read_lints", {"file_path": "sample.py"})
    assert res_lints.success is True
    assert "No syntax" in res_lints.output

    # go_to_definition
    res_def = await registry.execute("go_to_definition", {"symbol_name": "Calculator"})
    assert res_def.success is True
    assert "sample.py" in res_def.output


@pytest.mark.asyncio
async def test_spawn_subagent_production_guard(tmp_path: Path) -> None:
    # Default: allow_production_spawn=False -> denied
    registry_normal = ToolRegistry(tmp_path, allow_production_spawn=False)
    res_denied = await registry_normal.execute("spawn_subagent", {"role": "tester", "instruction": "run tests"})
    assert res_denied.success is False
    assert "restricted" in res_denied.error.lower()

    # With production authorized -> allowed
    registry_prod = ToolRegistry(tmp_path, allow_production_spawn=True)
    res_allowed = await registry_prod.execute("spawn_subagent", {"role": "tester", "instruction": "run tests"})
    assert res_allowed.success is True
    assert "subagent-1" in res_allowed.output


@pytest.mark.asyncio
async def test_git_and_safety_checkpoints(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path)

    # create_checkpoint
    res_cp = await registry.execute("create_checkpoint", {"name": "before_refactor"})
    assert res_cp.success is True
    assert "before_refactor" in res_cp.output

    # validate_syntax valid
    valid_file = tmp_path / "ok.py"
    valid_file.write_text("x = 1\n", encoding="utf-8")
    res_syn_ok = await registry.execute("validate_syntax", {"file_path": "ok.py"})
    assert res_syn_ok.success is True

    # validate_syntax invalid
    bad_file = tmp_path / "bad.py"
    bad_file.write_text("def broken(\n", encoding="utf-8")
    res_syn_bad = await registry.execute("validate_syntax", {"file_path": "bad.py"})
    assert res_syn_bad.success is False
    assert "SyntaxError" in res_syn_bad.error


@pytest.mark.asyncio
async def test_python_sandbox_execution(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path)
    res = await registry.execute("execute_python_sandbox", {"script_code": "print(21 * 2)"})
    assert res.success is True
    assert "42" in res.output
