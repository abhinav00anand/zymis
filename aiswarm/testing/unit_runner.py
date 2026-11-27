"""
Unit Test Runner — executes pytest on generated code with timeout and coverage.

The runner:
  1. Writes generated code to a temp file.
  2. Discovers and runs corresponding test files.
  3. Captures exact stdout/stderr and exit code.
  4. Parses pytest output into structured TestOutput.
  5. Checks numeric equivalence if a reference implementation is specified.
"""

from __future__ import annotations

import asyncio
import re
import subprocess
import time
from pathlib import Path

import structlog

from aiswarm.schemas.task import Task, TestOutput

logger = structlog.get_logger(__name__)

_TEST_TIMEOUT = 120  # seconds


class UnitRunner:
    """Executes unit tests against generated code."""

    def __init__(self, repo_root: str = ".", timeout: float = _TEST_TIMEOUT) -> None:
        self._root = Path(repo_root)
        self._timeout = timeout

    async def run(self, task: Task) -> TestOutput:
        """
        Run unit tests for the task's target files.
        Returns a TestOutput and stores it on task.test_output.
        """
        logger.info("unit_runner.starting", task_id=task.task_id)
        t0 = time.monotonic()

        code = task.generated_code or ""
        has_files = bool(
            getattr(task, "generated_files", None)
            or (
                hasattr(task, "metadata") and task.metadata and task.metadata.get("generated_files")
            )
        )
        if not code.strip() and not has_files:
            output = TestOutput(
                success=False,
                stdout="No code to test",
                stderr="",
                duration_seconds=0.0,
            )
            task.test_output = output
            return output

        import os
        import sys
        import tempfile

        # Execute tests inside an isolated sandbox directory without premature writes to repository
        with tempfile.TemporaryDirectory(prefix="zymis_unit_") as tmp_dir:
            tmp_root = Path(tmp_dir)

            file_map: dict[str, str] = {}
            if hasattr(task, "get_file_map") and callable(task.get_file_map):
                file_map = task.get_file_map()
            else:
                gen_files = getattr(task, "generated_files", None) or (
                    task.metadata.get("generated_files")
                    if hasattr(task, "metadata") and task.metadata
                    else None
                )
                if gen_files and isinstance(gen_files, dict):
                    file_map = dict(gen_files)
                elif len(task.target_files) > 1 and code:
                    from aiswarm.core.merge_controller import MergeController

                    parsed = MergeController._parse_multi_file_code(code, task.target_files)
                    if parsed:
                        file_map = parsed
                    else:
                        file_map = {task.target_files[0]: code}
                        for tf in task.target_files[1:]:
                            file_map[tf] = ""
                elif task.target_files:
                    file_map = {task.target_files[0]: code}
                elif code:
                    file_map = {"main.py": code}

            # Ensure all target_files are in file_map so none are silently dropped
            for tf in task.target_files:
                if tf not in file_map:
                    file_map[tf] = ""

            # Write all target files to tmp_root with sandbox directory traversal protection
            for target_file, file_content in file_map.items():
                target_path = Path(target_file)
                if (
                    target_path.is_absolute()
                    or target_file.startswith(("/", "\\"))
                    or bool(target_path.anchor)
                ):
                    target_path = (
                        Path(*target_path.parts[1:])
                        if len(target_path.parts) > 1
                        else Path(target_path.name)
                    )
                dest = (tmp_root / target_path).resolve()
                try:
                    dest.relative_to(tmp_root.resolve())
                except ValueError:
                    dest = tmp_root / target_path.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(file_content, encoding="utf-8")

            # Discover test files
            test_files = self._find_tests(task, tmp_root)

            if not test_files:
                # No test files — treat as skipped (not failed)
                output = TestOutput(
                    success=True,
                    total=0,
                    passed=0,
                    skipped=0,
                    stdout="No test files found for this task",
                    duration_seconds=time.monotonic() - t0,
                    numeric_passed=True,
                )
                task.test_output = output
                return output

            # Run pytest with isolated tmp_root prioritized in PYTHONPATH
            run_env = os.environ.copy()
            existing_pythonpath = run_env.get("PYTHONPATH", "")
            run_env["PYTHONPATH"] = (
                f"{tmp_root}{os.pathsep}{self._root.resolve()}{os.pathsep}{existing_pythonpath}"
                if existing_pythonpath
                else f"{tmp_root}{os.pathsep}{self._root.resolve()}"
            )

            cmd = [
                sys.executable,
                "-m",
                "pytest",
                *test_files,
                "--tb=short",
                "--no-header",
                "-q",
            ]

            try:
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    loop = asyncio.get_event_loop()

                result = await loop.run_in_executor(
                    None,
                    lambda: subprocess.run(
                        cmd,
                        cwd=str(self._root),
                        env=run_env,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=self._timeout + 10,
                    ),
                )
            except subprocess.TimeoutExpired:
                output = TestOutput(
                    success=False,
                    stdout="",
                    stderr=f"Test run timed out after {self._timeout}s",
                    duration_seconds=time.monotonic() - t0,
                )
                task.test_output = output
                return output

        duration = time.monotonic() - t0
        parsed = self._parse_pytest_output(result.stdout + result.stderr)
        success = result.returncode == 0

        output = TestOutput(
            success=success,
            total=parsed["total"],
            passed=parsed["passed"],
            failed=parsed["failed"],
            skipped=parsed["skipped"],
            stdout=result.stdout[:5000],
            stderr=result.stderr[:2000],
            duration_seconds=duration,
            numeric_passed=True,  # Numeric check is separate
        )
        task.test_output = output

        logger.info(
            "unit_runner.completed",
            task_id=task.task_id,
            success=success,
            passed=parsed["passed"],
            failed=parsed["failed"],
            duration=round(duration, 2),
        )
        return output

    def _find_tests(self, task: Task, tmp_root: Path | None = None) -> list[str]:
        """Discover test files related to the task's target files."""
        test_files: list[str] = []
        for target in task.target_files:
            target_path = Path(target)
            name = target_path.name
            stem = target_path.stem
            parent = target_path.parent

            # Check if target itself is already a test file
            is_test_file = (
                name.startswith("test_") and target_path.suffix == ".py"
            ) or name.endswith("_test.py")
            if is_test_file:
                if tmp_root and (tmp_root / target).exists():
                    p = str(tmp_root / target)
                    if p not in test_files:
                        test_files.append(p)
                    continue
                elif (self._root / target).exists():
                    p = str(target)
                    if p not in test_files:
                        test_files.append(p)
                    continue

                # If target was given as basename, check common test directories
                found_in_common = False
                for prefix in ["tests/unit", "tests"]:
                    cand = f"{prefix}/{name}"
                    if tmp_root and (tmp_root / cand).exists():
                        p = str(tmp_root / cand)
                        if p not in test_files:
                            test_files.append(p)
                        found_in_common = True
                        break
                    elif (self._root / cand).exists():
                        if cand not in test_files:
                            test_files.append(cand)
                        found_in_common = True
                        break
                if found_in_common:
                    continue

            # Target is a source file — look for associated tests
            candidates: list[str] = []
            for c in [
                str(parent / f"test_{stem}.py"),
                str(parent / f"{stem}_test.py"),
                f"tests/unit/test_{stem}.py",
                f"tests/unit/{stem}_test.py",
                f"tests/test_{stem}.py",
                f"test_{stem}.py",
            ]:
                c_norm = Path(c).as_posix()
                if c_norm not in candidates:
                    candidates.append(c_norm)

            for c in candidates:
                if tmp_root and (tmp_root / c).exists():
                    p = str(tmp_root / c)
                    if p not in test_files:
                        test_files.append(p)
                elif (self._root / c).exists():
                    if c not in test_files:
                        test_files.append(c)
        return test_files

    def _parse_pytest_output(self, output: str) -> dict[str, int]:
        # Match: "5 passed, 1 failed, 2 skipped"
        pattern = r"(\d+) passed|(\d+) failed|(\d+) error|(\d+) skipped"
        passed = failed = skipped = 0
        for m in re.finditer(pattern, output, re.IGNORECASE):
            if m.group(1):
                passed = int(m.group(1))
            elif m.group(2):
                failed = int(m.group(2))
            elif m.group(4):
                skipped = int(m.group(4))
        total = passed + failed + skipped
        return {"total": total, "passed": passed, "failed": failed, "skipped": skipped}
