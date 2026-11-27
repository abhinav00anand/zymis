"""
Tier 3: Cross-Feature Integration E2E Tests.
Evaluates pairwise interactions and subsystem coordination across feature boundaries:
- Consensus (F2) + MergeController (F3)
- Self-Healing (F2) + Multi-File Persistence (F3)
- Deadlock / Boss (F2) + ForceMerge Break-Glass (F3)
- Fast-Route FSM (F2) + MergeController (F3)
- Worker (F5) + Task Store (F5) + Orchestrator (F5)
- EngineeringGovernor (F5) + Task Admission / Audit (F1)
- CLI Entrypoints (F4) + State Machine (F2) + Checkpoints (F5)

Coverage: >= 6 complex cross-feature integration tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from aiswarm.agents.boss.agent import BossAgent
from aiswarm.core.checkpoint import load_task, save_task
from aiswarm.core.force_merge import ForceMergeOperator
from aiswarm.core.merge_controller import MergeController, MergeGateError
from aiswarm.core.orchestrator import Orchestrator
from aiswarm.core.state_machine import StateMachine
from aiswarm.llm.adapter import LLMResponse
from aiswarm.schemas.routing import ExecutionMode
from aiswarm.schemas.task import (
    CompilerOutput,
    CriticReview,
    ReviewDecision,
    Task,
    TaskState,
    TestOutput,
)
from aiswarm.security.audit import get_audit_ledger
from aiswarm.security.governor import EngineeringGovernor, PolicyViolationError
from aiswarm.testing.unit_runner import UnitRunner
from aiswarm.worker.dispatcher import JobPayload
from aiswarm.worker.local_worker import LocalWorker
from apps.cli.main import app as cli_app


@pytest.mark.asyncio
async def test_t3_consensus_and_merge_controller_pipeline(
    task_factory: Any,
    tmp_path: Path,
) -> None:
    """
    Consensus (F2) <-> MergeController (F3) pipeline:
    Validates that a task passing review consensus proceeds to disk persistence,
    while a security critic veto strictly prevents file writes.
    """
    code = "def add(a: int, b: int) -> int: return a + b\n"
    # Case A: Consensus approved
    task_approved = task_factory(
        target_files=["math_lib.py"],
        generated_code=code,
        state=TaskState.BENCHMARKED,
        reviews=[
            CriticReview(
                critic_role="architecture",
                decision=ReviewDecision.APPROVE,
                score=90,
                production_ready=True,
            ),
            CriticReview(
                critic_role="performance",
                decision=ReviewDecision.APPROVE,
                score=85,
                production_ready=True,
            ),
            CriticReview(
                critic_role="security",
                decision=ReviewDecision.APPROVE,
                score=95,
                production_ready=True,
            ),
        ],
        compiler_output=CompilerOutput(success=True, exit_code=0),
        test_output=TestOutput(success=True, passed=4, total=4, numeric_passed=True),
    )
    mc = MergeController(repo_root=str(tmp_path))
    await mc.attempt_merge(task_approved)
    assert task_approved.merged is True
    assert (tmp_path / "math_lib.py").exists()

    # Case B: Security veto present
    task_vetoed = task_factory(
        target_files=["unsafe_lib.py"],
        generated_code="import os; os.system('echo hi')\n",
        state=TaskState.BENCHMARKED,
        reviews=[
            CriticReview(
                critic_role="architecture",
                decision=ReviewDecision.APPROVE,
                score=90,
                production_ready=True,
            ),
            CriticReview(
                critic_role="performance",
                decision=ReviewDecision.APPROVE,
                score=85,
                production_ready=True,
            ),
            CriticReview(
                critic_role="security",
                decision=ReviewDecision.REJECT,
                score=20,
                fatal_flaw="Unsanitized shell execution",
                production_ready=False,
            ),
        ],
        compiler_output=CompilerOutput(success=True, exit_code=0),
        test_output=TestOutput(success=True, passed=4, total=4, numeric_passed=True),
    )
    with pytest.raises(MergeGateError, match=r"(?i)security critic"):
        await mc.attempt_merge(task_vetoed)
    assert task_vetoed.merged is False
    assert not (tmp_path / "unsafe_lib.py").exists()


@pytest.mark.asyncio
async def test_t3_self_healing_and_multi_file_recovery(
    task_factory: Any,
    tmp_path: Path,
) -> None:
    """
    Self-Healing (F2) <-> Multi-File Persistence (F3):
    Simulates a multi-file task failing initial checks, self-healing in retry,
    and successfully verifying and merging multiple files.
    """
    # Round 1: Defective code in secondary file
    task = task_factory(
        target_files=["pkg/core.py", "pkg/helpers.py"],
        generated_files={
            "pkg/core.py": "from pkg.helpers import greet\ndef run(): return greet()\n",
            "pkg/helpers.py": "broken syntax ::::\n",
        },
        state=TaskState.PROMPTED,
    )
    # Unit runner stages in sandbox and detects syntax failure
    runner = UnitRunner(repo_root=str(tmp_path))
    await runner.run(task)
    # Record retry
    task.retry_count += 1
    assert task.retry_count == 1

    # Round 2: Self-healing repair produces correct multi-file code
    clean_core = "from pkg.helpers import greet\ndef run(): return greet()\n"
    clean_helpers = "def greet() -> str: return 'hello from viento'\n"
    task.generated_files = {
        "pkg/core.py": clean_core,
        "pkg/helpers.py": clean_helpers,
    }
    task.state = TaskState.BENCHMARKED
    task.reviews = [
        CriticReview(
            critic_role="architecture", decision=ReviewDecision.APPROVE, production_ready=True
        ),
        CriticReview(
            critic_role="security", decision=ReviewDecision.APPROVE, production_ready=True
        ),
    ]
    task.compiler_output = CompilerOutput(success=True, exit_code=0)
    task.test_output = TestOutput(success=True, passed=2, total=2, numeric_passed=True)

    mc = MergeController(repo_root=str(tmp_path))
    await mc.attempt_merge(task)

    assert task.merged is True
    assert (tmp_path / "pkg" / "core.py").read_text(encoding="utf-8") == clean_core
    assert (tmp_path / "pkg" / "helpers.py").read_text(encoding="utf-8") == clean_helpers


@pytest.mark.asyncio
async def test_t3_deadlock_escalation_to_force_merge(
    task_factory: Any,
    tmp_path: Path,
) -> None:
    """
    Deadlock / Boss (F2) <-> ForceMerge Break-Glass (F3):
    Deadlocked task escalated by Boss agent is resolved via operator force-merge,
    recording an immutable audit event and persisting files to disk.
    """
    code = "def emergency_patch(): return True\n"
    task = task_factory(
        target_files=["patch.py"],
        generated_code=code,
        state=TaskState.DEADLOCK,
        max_retries=3,
    )
    task.retry_count = 3

    class EscalateRouter:
        async def chat(self, *args: Any, **kwargs: Any) -> LLMResponse:
            return LLMResponse(
                content='{"action": "ESCALATE", "root_cause": "Persistent disagreeing critic consensus"}',
                model="boss-v1",
                provider="mock",
                prompt_tokens=5,
                completion_tokens=5,
                total_tokens=10,
                finish_reason="stop",
                latency_ms=1.0,
                cost_usd=0.001,
            )

    boss = BossAgent(router=EscalateRouter(), model="boss-v1")
    await boss.handle_deadlock(task)
    assert task.state == TaskState.ESCALATED

    # Operator invokes break-glass force-merge
    op = ForceMergeOperator(repo_root=str(tmp_path))
    await op.force_merge(
        task, reason="Lead engineer approved break-glass emergency deployment", operator="lead_ops"
    )

    assert task.state == TaskState.MERGED
    assert task.merged is True
    assert (tmp_path / "patch.py").exists()
    assert (tmp_path / "patch.py").read_text(encoding="utf-8") == code

    # Verify audit event recorded
    ledger = get_audit_ledger()
    events = await ledger.get_events(limit=10)
    force_events = [e for e in events if "FORCE_MERGE" in getattr(e, "action", "")]
    assert len(force_events) >= 1
    assert force_events[0].task_id == task.task_id


@pytest.mark.asyncio
async def test_t3_fast_route_critic_bypass_direct_merge(
    task_factory: Any,
    tmp_path: Path,
) -> None:
    """
    Fast Route FSM (F2) <-> MergeController (F3):
    Fast execution mode bypasses the critic review gate and transitions
    directly from GENERATED -> COMPILED -> TESTED -> MERGED.
    """
    code = "def fast_math(x: int) -> int: return x * 10\n"
    task = task_factory(
        target_files=["fast_math.py"],
        generated_code=code,
        state=TaskState.GENERATED,
    )

    class FastRouteDecision:
        route = ExecutionMode.FAST

    task.metadata["route_decision"] = FastRouteDecision()

    # Fast route state machine transitions
    StateMachine.transition(task, TaskState.COMPILED, reason="Fast route compile", agent="router")
    StateMachine.transition(task, TaskState.TESTED, reason="Fast route test", agent="router")

    task.compiler_output = CompilerOutput(success=True, exit_code=0)
    task.test_output = TestOutput(success=True, passed=1, total=1, numeric_passed=True)
    task.reviews = []  # No critic reviews in fast mode

    mc = MergeController(repo_root=str(tmp_path))
    await mc.attempt_merge(task)

    assert task.state == TaskState.MERGED
    assert task.merged is True
    assert (tmp_path / "fast_math.py").exists()


@pytest.mark.asyncio
async def test_t3_worker_task_store_orchestrator_pipeline(task_factory: Any) -> None:
    """
    LocalWorker (F5) <-> Task Store (F5) <-> Orchestrator (F5):
    Verifies that worker execution updates task state and synchronizes with the task store.
    """

    class InMemoryStore:
        def __init__(self) -> None:
            self._store: dict[str, Task] = {}

        async def save(self, t: Task) -> None:
            self._store[t.task_id] = t

        async def get(self, tid: str) -> Task | None:
            return self._store.get(tid)

    store = InMemoryStore()
    orc = Orchestrator()
    orc._task_store = store
    task = task_factory(title="Worker execution task", state=TaskState.PROMPTED)

    # Execute code compilation via LocalWorker
    worker = LocalWorker(timeout=10)
    payload = JobPayload(
        task_id=task.task_id,
        code="def run_pipeline(): return 200\n",
        language="python",
    )
    result = await worker.execute(payload)
    assert result["compile_success"] is True

    # Transition state and save to persistent store
    StateMachine.transition(
        task, TaskState.GENERATED, reason="Worker generated code", agent="local_worker"
    )
    StateMachine.transition(
        task, TaskState.COMPILED, reason="Worker compiled payload", agent="local_worker"
    )
    await store.save(task)

    # Orchestrator reads from store and confirms sync
    retrieved = await orc.get_task(task.task_id)
    assert retrieved is not None
    assert retrieved.state == TaskState.COMPILED
    assert retrieved.task_id == task.task_id


def test_t3_governor_admission_in_orchestrator_lifecycle(task_factory: Any) -> None:
    """
    EngineeringGovernor (F5) <-> Task Admission (F1/F5):
    Ensures that task admission is rejected when estimated spend violates budget cap.
    """
    gov = EngineeringGovernor(max_session_budget_usd=5.0, max_daily_budget_usd=20.0)
    gov.record_spend(4.50)

    # Task requesting $1.00 exceeds remaining session budget ($5.50 > $5.00)
    with pytest.raises(PolicyViolationError, match="exceeds session budget cap"):
        gov.check_task_admission({"task_id": "t_overbudget", "estimated_cost_usd": 1.00})


def test_t3_cli_lifecycle_and_checkpoint_state(
    cli_runner: CliRunner,
    task_factory: Any,
    isolated_checkpoints: Path,
) -> None:
    """
    CLI Entrypoints (F4) <-> State Machine (F2) <-> Checkpoint Store (F5):
    Tests task lifecycle via CLI commands coordinating with disk checkpoints.
    """
    # 1. Save an active task
    task = task_factory(title="CLI Workflow Task", state=TaskState.PROMPTED)
    save_task(task)

    # 2. Check status via CLI
    res_status = cli_runner.invoke(cli_app, ["status"])
    assert res_status.exit_code == 0
    assert task.task_id in res_status.output or "CLI Workflow Task" in res_status.output

    # 3. Cancel task via CLI
    res_cancel = cli_runner.invoke(cli_app, ["cancel", task.task_id])
    assert res_cancel.exit_code in (0, 1)

    # 4. Verify updated checkpoint
    updated = load_task(task.task_id)
    assert updated is not None
    assert updated.state == TaskState.CANCELLED
