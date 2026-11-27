"""Unit tests for the merge controller gate logic."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from aiswarm.core.merge_controller import MergeController, MergeGateError
from aiswarm.schemas.task import (
    Task,
    TaskState,
    CriticReview,
    ReviewDecision,
    CompilerOutput,
    TestOutput,
)
from aiswarm.utils.hashing import sha256_hex


def _approved_task(tmp_dir: str) -> Task:
    code = "def hello():\n    return 'world'\n"
    task = Task(title="Test", description="Test task")
    task.state = TaskState.BENCHMARKED
    task.generated_code = code
    task.generated_code_hash = sha256_hex(code)
    task.target_files = ["output.py"]
    task.reviews = [
        CriticReview(
            critic_role="architecture",
            decision=ReviewDecision.APPROVE,
            production_ready=True,
            score=80,
        ),
        CriticReview(
            critic_role="performance",
            decision=ReviewDecision.APPROVE,
            production_ready=True,
            score=80,
        ),
        CriticReview(
            critic_role="security", decision=ReviewDecision.APPROVE, production_ready=True, score=80
        ),
    ]
    task.compiler_output = CompilerOutput(success=True, exit_code=0)
    task.test_output = TestOutput(success=True, passed=5, total=5, numeric_passed=True)
    return task


@pytest.mark.asyncio
class TestMergeController:
    async def test_successful_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task = _approved_task(tmp)
            mc = MergeController(repo_root=tmp)
            written = await mc.attempt_merge(task)
            assert len(written) == 1
            assert task.merged is True
            assert task.state == TaskState.MERGED
            assert Path(written[0]).read_text() == task.generated_code

    async def test_no_code_blocks_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task = _approved_task(tmp)
            task.generated_code = None
            mc = MergeController(repo_root=tmp)
            with pytest.raises(MergeGateError, match="No generated code"):
                await mc.attempt_merge(task)

    async def test_security_veto_blocks_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task = _approved_task(tmp)
            task.reviews[2] = CriticReview(
                critic_role="security",
                decision=ReviewDecision.REJECT,
                production_ready=False,
                fatal_flaw="RCE vulnerability",
            )
            mc = MergeController(repo_root=tmp)
            with pytest.raises(MergeGateError, match="Security critic"):
                await mc.attempt_merge(task)

    async def test_compile_failure_blocks_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task = _approved_task(tmp)
            task.compiler_output = CompilerOutput(success=False, stderr="SyntaxError")
            mc = MergeController(repo_root=tmp)
            with pytest.raises(MergeGateError, match="Compilation failed"):
                await mc.attempt_merge(task)

    async def test_test_failure_blocks_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task = _approved_task(tmp)
            task.test_output = TestOutput(success=False, failed=2)
            mc = MergeController(repo_root=tmp)
            with pytest.raises(MergeGateError, match="Tests failed"):
                await mc.attempt_merge(task)

    async def test_numeric_failure_blocks_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task = _approved_task(tmp)
            task.test_output = TestOutput(
                success=True,
                passed=5,
                numeric_passed=False,
            )
            mc = MergeController(repo_root=tmp)
            with pytest.raises(MergeGateError, match="Numeric"):
                await mc.attempt_merge(task)

    async def test_hash_mismatch_blocks_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task = _approved_task(tmp)
            task.generated_code_hash = "deadbeef" * 8  # wrong hash
            mc = MergeController(repo_root=tmp)
            with pytest.raises(MergeGateError, match="hash mismatch"):
                await mc.attempt_merge(task)

    async def test_path_traversal_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mc = MergeController(repo_root=tmp)
            with pytest.raises(MergeGateError, match="traversal|absolute"):
                mc._safe_dest("../../etc/passwd")

    async def test_absolute_path_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mc = MergeController(repo_root=tmp)
            with pytest.raises(MergeGateError, match="traversal|absolute"):
                mc._safe_dest("/etc/passwd")

    async def test_valid_relative_path_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mc = MergeController(repo_root=tmp)
            dest = mc._safe_dest("output/module.py")
            assert str(dest).startswith(tmp)
            assert "module.py" in str(dest)

    async def test_multi_file_partitioned_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task = _approved_task(tmp)
            task.target_files = ["pkg/module_a.py", "pkg/module_b.py"]
            multi_code = (
                "### FILE: pkg/module_a.py\n"
                "def func_a() -> str:\n"
                "    return 'alpha'\n\n"
                "### FILE: pkg/module_b.py\n"
                "def func_b() -> str:\n"
                "    return 'beta'\n"
            )
            task.generated_code = multi_code
            task.generated_code_hash = sha256_hex(multi_code)

            mc = MergeController(repo_root=tmp)
            written = await mc.attempt_merge(task)
            assert len(written) == 2
            path_a = Path(tmp) / "pkg" / "module_a.py"
            path_b = Path(tmp) / "pkg" / "module_b.py"
            assert path_a.exists() and "return 'alpha'" in path_a.read_text(encoding="utf-8")
            assert path_b.exists() and "return 'beta'" in path_b.read_text(encoding="utf-8")

    async def test_multi_file_generated_files_dict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task = _approved_task(tmp)
            task.target_files = ["app/main.py", "app/utils.py"]
            task.generated_files = {
                "app/main.py": "def main() -> None: pass",
                "app/utils.py": "def helper() -> int: return 42",
            }
            mc = MergeController(repo_root=tmp)
            written = await mc.attempt_merge(task)
            assert len(written) == 2
            main_file = Path(tmp) / "app" / "main.py"
            utils_file = Path(tmp) / "app" / "utils.py"
            assert "def main()" in main_file.read_text(encoding="utf-8")
            assert "helper() -> int" in utils_file.read_text(encoding="utf-8")

    async def test_comments_never_parsed_as_filenames(self) -> None:
        """Verify standard code comments (# comment, // comment) are not parsed as filenames."""
        code = (
            "# This is a standard Python comment\n"
            "x = 1\n"
            "# Another comment with path-like text: utils/helpers.py\n"
            "y = 2\n"
            "// C++ style comment: config.json\n"
            "-- SQL style comment: table.sql\n"
        )
        parsed = MergeController._parse_multi_file_code(code, ["output.py"])
        assert parsed == {}, f"Comments were parsed as filenames: {parsed}"

    async def test_multi_target_without_markers_preserves_all_files(self) -> None:
        """Verify all declared target files are written when no demarcation markers exist."""
        with tempfile.TemporaryDirectory() as tmp:
            task = _approved_task(tmp)
            task.target_files = ["main.py", "secondary.py", "tertiary.py"]
            task.generated_code = "print('primary code')\n"
            task.generated_code_hash = sha256_hex(task.generated_code)

            mc = MergeController(repo_root=tmp)
            written = await mc.attempt_merge(task)
            assert len(written) == 3
            assert (Path(tmp) / "main.py").exists()
            assert (Path(tmp) / "secondary.py").exists()
            assert (Path(tmp) / "tertiary.py").exists()
            assert (Path(tmp) / "main.py").read_text(encoding="utf-8") == "print('primary code')\n"
            assert (Path(tmp) / "secondary.py").read_text(encoding="utf-8") == ""
            assert (Path(tmp) / "tertiary.py").read_text(encoding="utf-8") == ""

    async def test_metadata_generated_files_fallback(self) -> None:
        """Verify task.metadata['generated_files'] is used when task.generated_files is empty."""
        with tempfile.TemporaryDirectory() as tmp:
            task = _approved_task(tmp)
            task.target_files = ["a.py", "b.py"]
            task.metadata["generated_files"] = {
                "a.py": "a = 1\n",
                "b.py": "b = 2\n",
            }
            mc = MergeController(repo_root=tmp)
            written = await mc.attempt_merge(task)
            assert len(written) == 2
            assert (Path(tmp) / "a.py").read_text(encoding="utf-8") == "a = 1\n"
            assert (Path(tmp) / "b.py").read_text(encoding="utf-8") == "b = 2\n"

    async def test_multi_file_suffix_collision_prevention(self) -> None:
        """Verify foo.py and test_foo.py do not collide via substring suffix matching."""
        with tempfile.TemporaryDirectory() as tmp:
            task = _approved_task(tmp)
            task.target_files = ["foo.py", "test_foo.py"]
            code = (
                "### FILE: foo.py\n"
                "def foo():\n"
                "    return 42\n\n"
                "### FILE: test_foo.py\n"
                "def test_foo():\n"
                "    assert foo() == 42\n"
            )
            task.generated_code = code
            task.generated_code_hash = sha256_hex(code)

            mc = MergeController(repo_root=tmp)
            file_map = mc._resolve_file_map(task)
            assert "def foo():" in file_map["foo.py"]
            assert "def test_foo():" in file_map["test_foo.py"]

            written = await mc.attempt_merge(task)
            assert len(written) == 2
            assert "def foo():" in (Path(tmp) / "foo.py").read_text(encoding="utf-8")
            assert "def test_foo():" in (Path(tmp) / "test_foo.py").read_text(encoding="utf-8")

    async def test_multi_file_basename_collision_prevention(self) -> None:
        """Verify src/app.py and tests/app.py do not collide via greedy basename matching."""
        with tempfile.TemporaryDirectory() as tmp:
            task = _approved_task(tmp)
            task.target_files = ["src/app.py", "tests/app.py"]
            code = (
                "### FILE: src/app.py\n"
                "def run_app():\n"
                "    return 'running'\n\n"
                "### FILE: tests/app.py\n"
                "def test_app():\n"
                "    assert run_app() == 'running'\n"
            )
            task.generated_code = code
            task.generated_code_hash = sha256_hex(code)

            mc = MergeController(repo_root=tmp)
            file_map = mc._resolve_file_map(task)
            assert "def run_app():" in file_map["src/app.py"]
            assert "def test_app():" in file_map["tests/app.py"]

            written = await mc.attempt_merge(task)
            assert len(written) == 2
            assert "def run_app():" in (Path(tmp) / "src" / "app.py").read_text(encoding="utf-8")
            assert "def test_app():" in (Path(tmp) / "tests" / "app.py").read_text(encoding="utf-8")

    async def test_bare_file_comments_never_parsed_as_filenames(self) -> None:
        """Verify that bare '# FILE:\n' or '// FILE:\n' comments without a filename are not parsed as headers."""
        code = (
            "# FILE:\n"
            "def bar():\n"
            "    return 2\n"
            "// FILE:   \n"
            "int main() { return 0; }\n"
            "-- FILE:\n"
            "SELECT 1;\n"
        )
        parsed = MergeController._parse_multi_file_code(code, ["bar.py"])
        assert parsed == {}, f"Bare FILE: comments were parsed as headers: {parsed}"

    async def test_bare_file_comment_in_multi_file_code_preserves_content_and_targets(self) -> None:
        """Verify code following a bare '# FILE:' line remains part of file content without creating spurious keys or emptying targets."""
        with tempfile.TemporaryDirectory() as tmp:
            task = _approved_task(tmp)
            task.target_files = ["foo.py", "bar.py"]
            code = (
                "### FILE: foo.py\n"
                "# FILE:\n"
                "def foo():\n"
                "    return 1\n\n"
                "### FILE: bar.py\n"
                "// FILE:\n"
                "def bar():\n"
                "    return 2\n"
            )
            task.generated_code = code
            task.generated_code_hash = sha256_hex(code)

            mc = MergeController(repo_root=tmp)
            file_map = mc._resolve_file_map(task)
            assert set(file_map.keys()) == {"foo.py", "bar.py"}
            assert "# FILE:\ndef foo():" in file_map["foo.py"]
            assert "// FILE:\ndef bar():" in file_map["bar.py"]
            assert "def foo():" not in file_map
            assert "def bar():" not in file_map

            written = await mc.attempt_merge(task)
            assert len(written) == 2
            foo_text = (Path(tmp) / "foo.py").read_text(encoding="utf-8")
            bar_text = (Path(tmp) / "bar.py").read_text(encoding="utf-8")
            assert "# FILE:\ndef foo():" in foo_text
            assert "// FILE:\ndef bar():" in bar_text


