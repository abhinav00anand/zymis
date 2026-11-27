"""Unit tests for the UnitRunner sandbox execution and test discovery."""

from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
import pytest

from aiswarm.schemas.task import Task, TaskClass, TaskState, TestOutput
from aiswarm.testing.unit_runner import UnitRunner


def _make_task(title: str = "Test Task", target_files: list[str] | None = None) -> Task:
    return Task(
        title=title,
        description="UnitRunner test task",
        task_class=TaskClass.FEATURE,
        target_files=target_files or ["sample.py"],
    )


@pytest.mark.asyncio
async def test_unit_runner_no_name_error_on_run():
    """Verify UnitRunner does not crash with NameError: name 'tmp_root' is not defined."""
    runner = UnitRunner()
    task = _make_task(target_files=["foo.py"])
    task.generated_code = "def foo(): return 42\n"

    output = await runner.run(task)
    assert isinstance(output, TestOutput)
    # No test file exists in repo root for foo.py — treated as skipped / no test files found
    assert output.success is True
    assert "No test files found" in output.stdout
    assert task.test_output is output


@pytest.mark.asyncio
async def test_unit_runner_empty_code_returns_failure():
    runner = UnitRunner()
    task = _make_task(target_files=["sample.py"])
    task.generated_code = ""

    output = await runner.run(task)
    assert output.success is False
    assert output.stdout == "No code to test"


@pytest.mark.asyncio
async def test_unit_runner_single_file_execution_and_pass(tmp_path):
    """Verify single-file code is staged into sandbox and tests pass."""
    # Create test directory in fake repo root
    test_dir = tmp_path / "tests" / "unit"
    test_dir.mkdir(parents=True, exist_ok=True)
    test_file = test_dir / "test_calculator.py"
    test_file.write_text(
        "def test_add():\n"
        "    from calculator import add\n"
        "    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    runner = UnitRunner(repo_root=str(tmp_path))
    task = _make_task(target_files=["calculator.py"])
    task.generated_code = (
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
    )

    output = await runner.run(task)
    assert output.success is True
    assert output.passed >= 1
    assert output.failed == 0
    assert task.test_output.success is True


@pytest.mark.asyncio
async def test_unit_runner_single_file_test_failure(tmp_path):
    """Verify failing tests are captured accurately in TestOutput."""
    test_dir = tmp_path / "tests" / "unit"
    test_dir.mkdir(parents=True, exist_ok=True)
    test_file = test_dir / "test_buggy.py"
    test_file.write_text(
        "def test_subtract():\n"
        "    from buggy import sub\n"
        "    assert sub(10, 4) == 6\n",
        encoding="utf-8",
    )

    runner = UnitRunner(repo_root=str(tmp_path))
    task = _make_task(target_files=["buggy.py"])
    task.generated_code = (
        "def sub(a: int, b: int) -> int:\n"
        "    return a + b  # Intentional bug\n"
    )

    output = await runner.run(task)
    assert output.success is False
    assert output.failed >= 1


@pytest.mark.asyncio
async def test_unit_runner_multi_file_execution_with_demarcation(tmp_path):
    """Verify multi-file outputs with explicit FILE markers are staged and tested."""
    test_dir = tmp_path / "tests" / "unit"
    test_dir.mkdir(parents=True, exist_ok=True)
    test_file = test_dir / "test_add.py"
    test_file.write_text(
        "def test_ops():\n"
        "    from ops.add import add\n"
        "    from ops.mul import mul\n"
        "    assert add(3, 4) == 7\n"
        "    assert mul(3, 4) == 12\n",
        encoding="utf-8",
    )

    runner = UnitRunner(repo_root=str(tmp_path))
    task = _make_task(target_files=["ops/add.py", "ops/mul.py"])
    task.generated_code = (
        "# FILE: ops/add.py\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n\n"
        "# FILE: ops/mul.py\n"
        "def mul(a: int, b: int) -> int:\n"
        "    return a * b\n"
    )

    output = await runner.run(task)
    assert output.success is True
    assert output.passed >= 1


@pytest.mark.asyncio
async def test_unit_runner_multi_file_dict_in_task_generated_files(tmp_path):
    """Verify task.generated_files dictionary is honored directly."""
    test_dir = tmp_path / "tests" / "unit"
    test_dir.mkdir(parents=True, exist_ok=True)
    test_file = test_dir / "test_greeter.py"
    test_file.write_text(
        "def test_greet():\n"
        "    from greeter import greet\n"
        "    assert greet('World') == 'Hello, World!'\n",
        encoding="utf-8",
    )

    runner = UnitRunner(repo_root=str(tmp_path))
    task = _make_task(target_files=["greeter.py"])
    task.generated_files = {
        "greeter.py": "def greet(name: str) -> str:\n    return f'Hello, {name}!'\n"
    }

    output = await runner.run(task)
    assert output.success is True
    assert output.passed >= 1


@pytest.mark.asyncio
async def test_unit_runner_metadata_generated_files(tmp_path):
    """Verify task.metadata['generated_files'] is honored when generated_files is not set."""
    test_dir = tmp_path / "tests" / "unit"
    test_dir.mkdir(parents=True, exist_ok=True)
    test_file = test_dir / "test_config.py"
    test_file.write_text(
        "def test_config():\n"
        "    from config import get_val\n"
        "    assert get_val() == 99\n",
        encoding="utf-8",
    )

    runner = UnitRunner(repo_root=str(tmp_path))
    task = _make_task(target_files=["config.py"])
    task.metadata["generated_files"] = {
        "config.py": "def get_val() -> int:\n    return 99\n"
    }

    output = await runner.run(task)
    assert output.success is True
    assert output.passed >= 1


@pytest.mark.asyncio
async def test_unit_runner_sandbox_isolation_and_no_premature_repo_writes(tmp_path):
    """Ensure generated code is executed in temporary sandbox and NOT written to repo root."""
    test_dir = tmp_path / "tests" / "unit"
    test_dir.mkdir(parents=True, exist_ok=True)
    test_file = test_dir / "test_isolated.py"
    test_file.write_text(
        "def test_isolated():\n"
        "    from isolated import val\n"
        "    assert val == 100\n",
        encoding="utf-8",
    )

    runner = UnitRunner(repo_root=str(tmp_path))
    task = _make_task(target_files=["isolated.py"])
    task.generated_code = "val = 100\n"

    output = await runner.run(task)
    assert output.success is True

    # Crucial check: repo_root must NOT contain isolated.py
    assert not (tmp_path / "isolated.py").exists(), (
        "UnitRunner must not write target files to repo_root prematurely!"
    )


@pytest.mark.asyncio
async def test_unit_runner_temporary_directory_cleanup(tmp_path, monkeypatch):
    """Verify temporary directory is cleaned up when test execution finishes."""
    test_dir = tmp_path / "tests" / "unit"
    test_dir.mkdir(parents=True, exist_ok=True)
    test_file = test_dir / "test_clean.py"
    test_file.write_text(
        "def test_clean():\n"
        "    from clean import ok\n"
        "    assert ok() is True\n",
        encoding="utf-8",
    )

    created_tmp_dirs: list[Path] = []
    real_temp_dir = tempfile.TemporaryDirectory

    class SpyTemporaryDirectory(real_temp_dir):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created_tmp_dirs.append(Path(self.name))

    monkeypatch.setattr(tempfile, "TemporaryDirectory", SpyTemporaryDirectory)

    runner = UnitRunner(repo_root=str(tmp_path))
    task = _make_task(target_files=["clean.py"])
    task.generated_code = "def ok(): return True\n"

    output = await runner.run(task)
    assert output.success is True
    assert len(created_tmp_dirs) == 1
    # Verify the temporary directory was deleted
    assert not created_tmp_dirs[0].exists(), "Sandbox temporary directory was not cleaned up!"


@pytest.mark.asyncio
async def test_unit_runner_discovers_and_executes_target_test_file(tmp_path):
    """Verify target_files=['test_calc.py'] discovers and executes the test file directly."""
    runner = UnitRunner(repo_root=str(tmp_path))
    task = _make_task(target_files=["test_calc.py"])
    task.generated_code = (
        "def test_addition():\n"
        "    assert 1 + 1 == 2\n"
    )

    output = await runner.run(task)
    assert output.success is True
    assert output.passed == 1
    assert output.failed == 0
    assert "No test files found" not in output.stdout


def test_unit_runner_find_tests_direct_and_colocated(tmp_path):
    """Verify _find_tests identifies direct test targets and co-located test candidates."""
    runner = UnitRunner(repo_root=str(tmp_path))

    # Case 1: Target is a test file in tmp_path
    (tmp_path / "test_calc.py").write_text("def test_ok(): pass", encoding="utf-8")
    task1 = _make_task(target_files=["test_calc.py"])
    found1 = runner._find_tests(task1, tmp_path)
    assert str(tmp_path / "test_calc.py") in found1

    # Case 2: Target is a source file with co-located test in tmp_path
    services_dir = tmp_path / "services"
    services_dir.mkdir(parents=True, exist_ok=True)
    (services_dir / "calc.py").write_text("def add(a, b): return a + b", encoding="utf-8")
    (services_dir / "test_calc.py").write_text("def test_add(): pass", encoding="utf-8")

    task2 = _make_task(target_files=["services/calc.py"])
    found2 = runner._find_tests(task2, tmp_path)
    assert str(services_dir / "test_calc.py") in found2
