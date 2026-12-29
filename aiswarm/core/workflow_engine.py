"""
Zymis Single-Lane Workflow Engine.

Direct execution pipeline:
  1. Prompt & inject domain constitution
  2. Direct CoderAgent generation with workspace tools
  3. Pre-check validation (syntax, type checks)
  4. Build & Unit test verification
  5. Deterministic merge to workspace
"""

from __future__ import annotations

import asyncio
import os
from typing import TYPE_CHECKING

import structlog

from aiswarm.schemas.task import Task, TaskState
from aiswarm.core.state_machine import StateMachine
from aiswarm.core.retry_engine import RetryEngine, RetryPolicy, RetryExhausted
from aiswarm.core.merge_controller import MergeGateError, MergeController

if TYPE_CHECKING:
    from aiswarm.core.orchestrator import Orchestrator

logger = structlog.get_logger(__name__)


class WorkflowEngine:
    """Drives tasks through the high-velocity single-lane execution pipeline."""

    def __init__(self, orchestrator: "Orchestrator") -> None:
        self._orc = orchestrator
        base_delay = 0.01 if os.getenv("PYTEST_CURRENT_TEST") else 1.0
        self._retry = RetryEngine(RetryPolicy(max_attempts=3, base_delay=base_delay))

    async def run(self, task: Task) -> Task:
        """Execute the single-lane pipeline for a task."""
        from datetime import datetime, timezone

        task.started_at = datetime.now(timezone.utc)
        logger.info("workflow.single_lane_started", task_id=task.task_id, title=task.title)

        try:
            while True:
                if task.retry_count >= task.max_retries:
                    StateMachine.transition(
                        task,
                        TaskState.DEADLOCK,
                        reason=f"Max retries ({task.max_retries}) exceeded",
                        agent="workflow_engine",
                    )
                    boss = self._orc.get_agent("boss")
                    if boss and hasattr(boss, "handle_deadlock"):
                        resolution = await boss.handle_deadlock(task)
                        if (
                            isinstance(resolution, dict)
                            and resolution.get("action") == "RETRY_WITH_DIRECTIVE"
                        ):
                            task.retry_count = 0
                            task.max_retries += 1
                            continue
                    break

                try:
                    # 1. Prompt
                    await self._stage_prompt(task)

                    # 2. Direct Code Generation
                    await self._stage_generate(task)

                    # 3. Pre-check (Syntax & Safety)
                    if not await self._stage_precheck(task):
                        task.retry_count += 1
                        self._retry.record_failure(task.task_id, "Pre-check syntax failure")
                        await self._retry.wait(task.task_id)
                        continue

                    # 4. Compile & Test Verification
                    if not await self._stage_compile(task):
                        task.retry_count += 1
                        self._retry.record_failure(task.task_id, "Compilation failure")
                        await self._retry.wait(task.task_id)
                        continue

                    if not await self._stage_test(task):
                        task.retry_count += 1
                        self._retry.record_failure(task.task_id, "Test failure")
                        await self._retry.wait(task.task_id)
                        continue

                    # 5. Safe Merge
                    try:
                        await self._stage_merge(task)
                        self._retry.mark_success(task.task_id)
                        break
                    except MergeGateError as mg_exc:
                        task.retry_count += 1
                        logger.warning(
                            "workflow.merge_gate_failed",
                            task_id=task.task_id,
                            reason=str(mg_exc),
                        )
                        self._retry.record_failure(task.task_id, f"Merge gate failed: {mg_exc}")
                        if StateMachine.can_transition(task.state, TaskState.PROMPTED):
                            StateMachine.transition(
                                task,
                                TaskState.PROMPTED,
                                reason=f"Merge gate failed: {mg_exc}",
                                agent="workflow_engine",
                            )
                        await self._retry.wait(task.task_id)
                        continue

                except RetryExhausted as exc:
                    logger.error("workflow.retry_exhausted", task_id=task.task_id, error=str(exc))
                    StateMachine.transition(
                        task,
                        TaskState.DEADLOCK,
                        reason=str(exc),
                        agent="workflow_engine",
                    )
                    break

        except asyncio.CancelledError:
            task.transition(
                TaskState.CANCELLED, reason="Workflow cancelled", agent="workflow_engine"
            )
            raise

        except Exception as exc:  # noqa: BLE001
            logger.error("workflow.unexpected_error", task_id=task.task_id, error=str(exc))
            task.transition(
                TaskState.REJECTED,
                reason=f"Unexpected error: {exc}",
                agent="workflow_engine",
            )

        task.completed_at = datetime.now(timezone.utc)
        logger.info(
            "workflow.finished",
            task_id=task.task_id,
            final_state=task.state.value,
            retries=task.retry_count,
        )
        return task

    async def _stage_prompt(self, task: Task) -> None:
        if task.state != TaskState.PROMPTED:
            StateMachine.transition(
                task, TaskState.PROMPTED, "Preparing prompt", agent="workflow_engine"
            )

    async def _stage_generate(self, task: Task) -> None:
        coder = self._orc.get_agent("coder")
        if coder:
            await coder.run(task)
        StateMachine.transition(task, TaskState.GENERATED, "Code generated", agent="coder")

    async def _stage_precheck(self, task: Task) -> bool:
        precheck = self._orc.get_agent("precheck")
        if precheck:
            passed = await precheck.run(task)
            StateMachine.transition(task, TaskState.PRECHECKED, "Pre-check done", agent="precheck")
            if not passed:
                StateMachine.transition(
                    task, TaskState.PROMPTED, "Pre-check failed, re-prompting", agent="precheck"
                )
                return False
        else:
            StateMachine.transition(
                task, TaskState.PRECHECKED, "Pre-check skipped", agent="workflow_engine"
            )
        return True

    async def _stage_compile(self, task: Task) -> bool:
        compiler = self._orc.get_agent("compiler")
        if compiler:
            await compiler.run(task)
        if task.compiler_output and not task.compiler_output.success:
            self_healing = self._orc.get_agent("self_healing")
            if self_healing:
                diagnosis = self_healing.classify_failure(
                    task.compiler_output.stderr or "",
                    task.compiler_output.stdout or "",
                )
                task.metadata["self_healing_diagnosis"] = diagnosis
                repair = self_healing.attempt_auto_repair(task.generated_code or "", diagnosis)
                if repair.get("repaired"):
                    task.generated_code = repair["code"]
                    if compiler:
                        await compiler.run(task)
                    if task.compiler_output and task.compiler_output.success:
                        StateMachine.transition(
                            task,
                            TaskState.COMPILED,
                            "Compilation done after self-healing",
                            agent="compiler",
                        )
                        return True
            StateMachine.transition(
                task, TaskState.COMPILED, "Compilation failed", agent="compiler"
            )
            return False
        StateMachine.transition(task, TaskState.COMPILED, "Compilation done", agent="compiler")
        return True

    async def _stage_test(self, task: Task) -> bool:
        tester = self._orc.get_agent("tester")
        if tester:
            await tester.run(task)
        StateMachine.transition(task, TaskState.TESTED, "Tests done", agent="tester")
        if task.test_output and not task.test_output.success:
            return False
        return True

    async def _stage_merge(self, task: Task) -> None:
        merge_ctrl = self._orc.get_agent("merge_controller")
        if merge_ctrl:
            await merge_ctrl.run(task)
        else:
            ctrl = MergeController(repo_root=".", require_reviews=False)
            await ctrl.attempt_merge(task)
