"""Merge Controller."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path

import aiofiles
import structlog

from aiswarm.schemas.task import Task, TaskState
from aiswarm.core.state_machine import StateMachine

logger = structlog.get_logger(__name__)


class MergeGateError(Exception):
    """Raised when a merge gate is not satisfied."""


class MergeController:
    """
    Validates all gates and writes code to the target files.
    """

    def __init__(self, repo_root: str = ".") -> None:
        self._repo_root = Path(repo_root)

    def _gate_code_present(self, task: Task) -> None:
        has_code = bool(task.generated_code and task.generated_code.strip())
        has_files = bool(
            getattr(task, "generated_files", None)
            or (
                hasattr(task, "metadata") and task.metadata and task.metadata.get("generated_files")
            )
        )
        if not has_code and not has_files:
            raise MergeGateError("No generated code on task.")
        # Verify hash integrity if generated_code is set
        if task.generated_code:
            actual_hash = hashlib.sha256(task.generated_code.encode()).hexdigest()
            if task.generated_code_hash and actual_hash != task.generated_code_hash:
                raise MergeGateError(
                    f"Code hash mismatch. Expected {task.generated_code_hash!r}, got {actual_hash!r}."
                )

    @staticmethod
    def _parse_multi_file_code(code: str, target_files: list[str]) -> dict[str, str]:
        """Extract multi-file segments demarcated by explicit FILE headers."""
        # Match explicit delimiters like '### FILE: path/to/file.py', '# FILE: path/to/file.py',
        # '// FILE: path/to/file.cpp', '-- FILE: path/to/file.sql', or '--- FILE: path/to/file.yml'
        # Regular comments (e.g. '# comment' or '// comment') MUST NEVER match as filenames.
        pattern = re.compile(
            r"^(?:###|#|//|--+)[ \t]*FILE:[ \t]*([^\s\r\n][^\n\r]*)",
            re.MULTILINE | re.IGNORECASE,
        )
        matches = list(pattern.finditer(code))
        if not matches:
            return {}

        parsed: dict[str, str] = {}

        def _norm_path(p: str) -> str:
            cleaned = p.replace("\\", "/").strip().strip("'\"`")
            while cleaned.startswith("./"):
                cleaned = cleaned[2:]
            return cleaned.lstrip("/")

        norm_targets = [(_norm_path(tf), tf) for tf in target_files]

        for i, match in enumerate(matches):
            raw_path = match.group(1).strip().strip("-").strip("`").strip("'").strip('"').strip()
            norm_raw = _norm_path(raw_path)
            raw_name = Path(norm_raw).name

            matched_target: str | None = None

            # Phase 1: Exact path match (normalized)
            for ntf, tf in norm_targets:
                if ntf == norm_raw:
                    matched_target = tf
                    break

            # Phase 2: Path suffix match with directory separator boundary
            # Never do bare substring suffix matching on filenames.
            if matched_target is None and norm_raw:
                suffix_matches = []
                for ntf, tf in norm_targets:
                    if ntf.endswith("/" + norm_raw) or norm_raw.endswith("/" + ntf):
                        suffix_matches.append(tf)
                if len(suffix_matches) == 1:
                    matched_target = suffix_matches[0]

            # Phase 3: Basename match disambiguation
            # Only match if exactly one target file shares the same basename
            if matched_target is None and raw_name:
                basename_matches = [tf for ntf, tf in norm_targets if Path(ntf).name == raw_name]
                if len(basename_matches) == 1:
                    matched_target = basename_matches[0]

            target_key = matched_target or raw_path
            start_pos = match.end()
            end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(code)
            content = code[start_pos:end_pos].strip("\r\n")
            if content.startswith("```"):
                lines = content.splitlines()
                inner = lines[1:] if lines[0].startswith("```") else lines
                if inner and inner[-1].strip() == "```":
                    inner = inner[:-1]
                content = "\n".join(inner)
            parsed[target_key] = content
        return parsed

    def _resolve_file_map(self, task: Task) -> dict[str, str]:
        """Resolve a mapping of {relative_path: content} for the task."""
        if hasattr(task, "get_file_map") and callable(task.get_file_map):
            return task.get_file_map()

        gen_files = getattr(task, "generated_files", None)
        if not gen_files and hasattr(task, "metadata") and task.metadata:
            gen_files = task.metadata.get("generated_files")
            if gen_files and isinstance(gen_files, dict):
                task.generated_files = dict(gen_files)

        target_files = getattr(task, "target_files", []) or []
        if gen_files and isinstance(gen_files, dict):
            file_map = dict(gen_files)
            for tf in target_files:
                if tf not in file_map:
                    file_map[tf] = ""
            return file_map

        code = getattr(task, "generated_code", "") or ""
        if len(target_files) > 1 and code:
            parsed = self._parse_multi_file_code(code, target_files)
            if parsed:
                for tf in target_files:
                    if tf not in parsed:
                        parsed[tf] = ""
                return parsed
            # When multi-file markers are absent on a multi-target task,
            # map task.target_files[0] to generated_code and secondary target files to empty string
            file_map = {target_files[0]: code}
            for tf in target_files[1:]:
                file_map[tf] = ""
            return file_map
        elif target_files:
            return {target_files[0]: code}
        elif code:
            return {"main.py": code}
        return {}

    def _gate_critic_approval(self, task: Task) -> None:
        from aiswarm.schemas.routing import ExecutionMode

        metadata = getattr(task, "metadata", {}) or {}
        decision = metadata.get("route_decision")
        is_fast = False
        if decision:
            route = getattr(decision, "route", None)
            if route == ExecutionMode.FAST or route == "FAST":
                is_fast = True

        if is_fast:
            # FAST route tasks bypass critic reviews by design
            logger.info("merge.critic_gate_bypassed_for_fast_mode", task_id=task.task_id)
            return

        if not task.reviews:
            raise MergeGateError("No critic reviews found.")
        if task.is_security_vetoed():
            raise MergeGateError("Security critic issued a veto — merge blocked unconditionally.")
        if not task.is_approved():
            reasons = task.rejection_reasons()
            raise MergeGateError(
                f"Insufficient critic approval ({len(task.reviews)} reviews). Reasons: {reasons}"
            )

    def _gate_compilation(self, task: Task) -> None:
        if task.compiler_output is None:
            raise MergeGateError("No compiler output recorded.")
        if not task.compiler_output.success:
            raise MergeGateError(f"Compilation failed:\n{task.compiler_output.stderr[:1000]}")

    def _gate_tests(self, task: Task) -> None:
        if task.test_output is None:
            raise MergeGateError("No test output recorded.")
        if not task.test_output.success:
            raise MergeGateError(f"Tests failed ({task.test_output.failed} failures).")
        if not task.test_output.numeric_passed:
            raise MergeGateError(
                "Numeric equivalence test failed — wrong numerical result. "
                "Critic approval cannot override this gate."
            )

    def _gate_benchmark(self, task: Task) -> None:
        if task.benchmark_output is None:
            # Benchmark is optional for non-performance tasks
            return
        if not task.benchmark_output.passed:
            raise MergeGateError(
                "Benchmark gate failed. Performance below threshold.\n"
                f"Profiler output:\n{task.benchmark_output.profiler_output[:500]}"
            )

    def _safe_dest(self, file_path: str) -> Path:
        """
        Resolve destination path and enforce it stays within repo_root.

        Raises MergeGateError on any path traversal attempt (e.g. ``../../etc/passwd``
        or absolute paths that escape the repository root).
        """
        repo_abs = self._repo_root.resolve()
        # Reject absolute paths supplied by the task (could be /etc, /tmp, etc.)
        raw = Path(file_path)
        if raw.is_absolute() or file_path.startswith(("/", "\\")) or bool(raw.anchor):
            raise MergeGateError(
                f"Merge rejected: target file path is absolute: {file_path!r}. "
                "Target paths must be relative to the repository root."
            )
        dest = (repo_abs / raw).resolve()
        # Check that the resolved path is still inside the repo root
        try:
            dest.relative_to(repo_abs)
        except ValueError:
            raise MergeGateError(
                f"Merge rejected: path traversal detected. "
                f"Resolved path {str(dest)!r} escapes repository root {str(repo_abs)!r}."
            ) from None

        if dest == repo_abs:
            raise MergeGateError(
                f"Merge rejected: target path resolves to repository root itself: {file_path!r}."
            )
        return dest

    async def _write_files(self, task: Task) -> list[Path]:
        """Write generated code to target files (creates dirs as needed)."""
        written: list[Path] = []
        has_files = bool(
            getattr(task, "generated_files", None)
            or (
                hasattr(task, "metadata") and task.metadata and task.metadata.get("generated_files")
            )
        )
        if not task.target_files and not has_files:
            raise MergeGateError("No target files defined on task.")

        file_map = self._resolve_file_map(task)
        if not file_map:
            raise MergeGateError("No file content mapped to target files.")

        for file_path, content in file_map.items():
            dest = self._safe_dest(file_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            async with aiofiles.open(dest, "w", encoding="utf-8") as f:
                await f.write(content)
            written.append(dest)
            logger.info("merge.file_written", path=str(dest), task_id=task.task_id)
        return written

    async def attempt_merge(self, task: Task) -> list[Path]:
        """
        Run all gates and write files if every gate passes.

        Returns the list of written file paths.
        Raises MergeGateError on any failure.
        """
        logger.info("merge.attempt_started", task_id=task.task_id)

        self._gate_code_present(task)
        self._gate_critic_approval(task)
        self._gate_compilation(task)
        self._gate_tests(task)
        self._gate_benchmark(task)

        written = await self._write_files(task)

        task.merged = True
        task.merged_at = datetime.now(timezone.utc)
        task.merged_by = "merge_controller"
        task.completed_at = datetime.now(timezone.utc)

        StateMachine.transition(
            task,
            TaskState.MERGED,
            reason="All merge gates passed",
            agent="merge_controller",
            evidence={"files_written": [str(p) for p in written]},
        )

        logger.info(
            "merge.success",
            task_id=task.task_id,
            files=[str(p) for p in written],
        )
        return written

    async def run(self, task: Task) -> None:
        """Polymorphic agent run wrapper."""
        await self.attempt_merge(task)
