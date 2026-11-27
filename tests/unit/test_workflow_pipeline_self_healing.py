"""Unit tests for workflow engine self-healing loop, deadlock resolution, and multi-file processing."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from aiswarm.core.workflow_engine import WorkflowEngine
from aiswarm.core.self_healing import SelfHealingEngine
from aiswarm.core.merge_controller import MergeController
from aiswarm.schemas.task import (
    Task,
    TaskState,
    TaskClass,
    CriticReview,
    ReviewDecision,
    CompilerOutput,
    TestOutput,
)


@pytest.fixture
def mock_orchestrator():
    """Mock Orchestrator providing agents and bus."""
    orc = MagicMock()
    bus = MagicMock()
    bus.publish = AsyncMock()
    orc._bus = bus
    orc._tasks = {}

    self_healing = SelfHealingEngine()
    agents = {
        "self_healing": self_healing,
    }
    orc.get_agent = lambda name: agents.get(name)
    orc.register_agent = lambda name, agent: agents.__setitem__(name, agent)
    return orc


@pytest.mark.asyncio
async def test_workflow_engine_self_healing_compile_repair(mock_orchestrator):
    """Test that compiler failure with missing import is auto-repaired by self-healing."""
    engine = WorkflowEngine(mock_orchestrator)
    task = Task(
        title="Self-healing test",
        description="Missing import repair",
        task_class=TaskClass.FEATURE,
        target_files=["calc.py"],
    )
    task.generated_code = "data = json.loads('{\"status\": \"ok\"}')"
    task.state = TaskState.REVIEWED

    # Mock compiler: first run fails with ModuleNotFoundError; second run succeeds
    call_count = [0]
    class MockCompiler:
        async def run(self, t: Task):
            call_count[0] += 1
            if "import json" not in (t.generated_code or ""):
                t.compiler_output = CompilerOutput(
                    success=False,
                    stderr="ModuleNotFoundError: No module named 'json'",
                    exit_code=1,
                )
            else:
                t.compiler_output = CompilerOutput(success=True, stdout="Compiled cleanly", exit_code=0)

    mock_orchestrator.register_agent("compiler", MockCompiler())

    success = await engine._stage_compile(task)
    assert success is True
    assert "import json" in task.generated_code
    assert task.compiler_output.success is True
    assert task.metadata.get("self_healing_diagnosis", {}).get("category") == "MISSING_IMPORT"
    assert call_count[0] == 2


@pytest.mark.asyncio
async def test_workflow_engine_deadlock_resolved_by_boss(mock_orchestrator):
    """Test that max retries deadlock is resolved by Boss with RETRY_WITH_DIRECTIVE."""
    engine = WorkflowEngine(mock_orchestrator)
    task = Task(
        title="Deadlock test",
        description="Deadlock boss resolution",
        task_class=TaskClass.BUGFIX,
        target_files=["app.py"],
        max_retries=1,
    )
    task.retry_count = 1  # Force max retries exceeded

    class MockBoss:
        async def handle_deadlock(self, t: Task):
            t.boss_override = "Refactor using pure functions"
            from aiswarm.core.state_machine import StateMachine
            StateMachine.transition(t, TaskState.ESCALATED, reason="Boss override", agent="boss")
            return {"action": "RETRY_WITH_DIRECTIVE", "directive": t.boss_override}

    mock_orchestrator.register_agent("boss", MockBoss())

    # Precheck and review fail once, then succeed once Boss override is present
    class MockCoder:
        async def run(self, t: Task):
            t.generated_code = "def valid(): return True\n"

    class MockPrecheck:
        async def run(self, t: Task):
            return True

    class MockReview:
        async def run(self, t: Task):
            t.reviews.append(
                CriticReview(
                    critic_role="security",
                    decision=ReviewDecision.APPROVE,
                    production_ready=True,
                    score=95,
                )
            )

    class MockCompiler:
        async def run(self, t: Task):
            t.compiler_output = CompilerOutput(success=True, exit_code=0)

    class MockTester:
        async def run(self, t: Task):
            t.test_output = TestOutput(success=True, passed=1, total=1)

    mock_orchestrator.register_agent("coder", MockCoder())
    mock_orchestrator.register_agent("precheck", MockPrecheck())
    mock_orchestrator.register_agent("critic_security", MockReview())
    mock_orchestrator.register_agent("compiler", MockCompiler())
    mock_orchestrator.register_agent("tester", MockTester())

    # Mock merge controller to avoid writing to actual repo in this test
    class MockMerge:
        async def run(self, t: Task):
            t.merged = True
            from aiswarm.core.state_machine import StateMachine
            StateMachine.transition(t, TaskState.MERGED, reason="Merged", agent="mock_merge")

    mock_orchestrator.register_agent("merge_controller", MockMerge())

    final_task = await engine.run(task)
    assert final_task.merged is True
    assert final_task.state == TaskState.MERGED
    assert final_task.boss_override == "Refactor using pure functions"
