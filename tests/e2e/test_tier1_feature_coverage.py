"""
Tier 1: Feature Coverage E2E Tests.
Validates baseline requirements and public contracts across all 5 core feature areas:
- F1: Auth & Gateway Security
- F2: Consensus & Self-Healing
- F3: MergeController & Multi-File Persistence
- F4: CLI Entrypoints & Offline Mode
- F5: LocalWorker & Runtime Execution

Coverage: >= 28 comprehensive, opaque-box tests.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient
from typer.testing import CliRunner

from aiswarm.agents.boss.agent import BossAgent
from aiswarm.core.force_merge import ForceMergeOperator
from aiswarm.core.merge_controller import MergeController
from aiswarm.core.orchestrator import Orchestrator
from aiswarm.core.state_machine import StateMachine
from aiswarm.llm.adapter import LLMResponse
from aiswarm.rag.repository_indexer import RepositoryIndexer
from aiswarm.schemas.task import (
    BenchmarkOutput,
    CompilerOutput,
    CriticReview,
    ReviewDecision,
    Task,
    TaskState,
    TestOutput,
)
from aiswarm.security.governor import EngineeringGovernor
from aiswarm.testing.unit_runner import UnitRunner
from aiswarm.worker.dispatcher import JobPayload
from aiswarm.worker.local_worker import LocalWorker
from apps.cli.main import app as cli_app


# ═══════════════════════════════════════════════════════════════════════════════
# Feature Area 1: Auth & Gateway Security (F1)
# ═══════════════════════════════════════════════════════════════════════════════


def test_f1_t1_public_health_accessible(gateway_client: TestClient) -> None:
    """Public /health endpoint must be accessible without Bearer auth header."""
    resp = gateway_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("status") == "healthy"
    assert "version" in data
    assert "configured_keys" in data
    # Verify sensitive keys are masked
    for key_name, masked in data["configured_keys"].items():
        assert masked == "***", f"Key {key_name} was not properly masked"


def test_f1_t1_protected_endpoints_require_auth(
    gateway_client: TestClient,
    isolated_gateway_env: str,
) -> None:
    """Protected endpoints must return 401 Unauthorized when no Bearer token is provided."""
    protected_urls = ["/audit", "/cost/status", "/rag/status"]
    for url in protected_urls:
        resp = gateway_client.get(url)
        assert resp.status_code == 401, f"{url} allowed unauthenticated access"
        assert resp.headers.get("www-authenticate") == "Bearer"


def test_f1_t1_valid_bearer_token_authenticated(
    gateway_client: TestClient,
    isolated_gateway_env: str,
) -> None:
    """Protected endpoints must return 200 OK when a valid ZYMIS_API_KEY is supplied."""
    token = isolated_gateway_env
    headers = {"Authorization": f"Bearer {token}"}
    resp = gateway_client.get("/audit", headers=headers)
    assert resp.status_code == 200, f"/audit rejected valid token: {resp.text}"
    assert isinstance(resp.json(), list)

    resp_cost = gateway_client.get("/cost/status", headers=headers)
    assert resp_cost.status_code == 200


def test_f1_t1_cors_allowed_origin_preflight(gateway_client: TestClient) -> None:
    """Preflight OPTIONS request from allowed origin returns CORS allow headers."""
    headers = {
        "Origin": "http://localhost:3000",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "Authorization,Content-Type",
    }
    resp = gateway_client.options("/tasks", headers=headers)
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert resp.headers.get("access-control-allow-credentials") == "true"


@pytest.mark.asyncio
async def test_f1_t1_rag_indexer_skips_dotenv_and_secrets(
    repo_workspace: Any,
    spy_retriever: Any,
) -> None:
    """RAG indexer must skip .env variants, secrets, and private key files."""
    ws = repo_workspace(
        {
            "main.py": "print('hello')",
            ".env": "SECRET_KEY=123",
            ".env.production": "DB_PASS=xyz",
            "credentials.json": '{"secret": "xyz"}',
            "id_rsa": "BEGIN RSA PRIVATE KEY",
        }
    )
    indexer = RepositoryIndexer(repo_root=str(ws), retriever=spy_retriever)
    indexed_count = await indexer.index_all()

    assert indexed_count == 1
    assert "main.py" in spy_retriever.indexed_files
    assert ".env" not in spy_retriever.indexed_files
    assert ".env.production" not in spy_retriever.indexed_files
    assert "credentials.json" not in spy_retriever.indexed_files
    assert "id_rsa" not in spy_retriever.indexed_files


@pytest.mark.asyncio
async def test_f1_t1_rag_indexer_honors_gitignore(
    repo_workspace: Any,
    spy_retriever: Any,
) -> None:
    """RAG indexer must honor .gitignore patterns and ignore specified build/cache files."""
    ws = repo_workspace(
        {
            ".gitignore": "build/\n*.tmp.py\n",
            "src/app.py": "def run(): pass\n",
            "build/bundle.py": "print('bundle')",
            "src/cache.tmp.py": "# temp cache file",
        }
    )
    indexer = RepositoryIndexer(repo_root=str(ws), retriever=spy_retriever)
    await indexer.index_all()

    indexed = set(spy_retriever.indexed_files.keys())
    assert any("app.py" in p for p in indexed), "app.py should have been indexed"
    assert not any("bundle.py" in p for p in indexed), (
        "build/bundle.py should be ignored by .gitignore"
    )
    assert not any("cache.tmp.py" in p for p in indexed), "*.tmp.py should be ignored by .gitignore"


# ═══════════════════════════════════════════════════════════════════════════════
# Feature Area 2: Consensus & Self-Healing (F2)
# ═══════════════════════════════════════════════════════════════════════════════


def test_f2_t1_quorum_single_critic_approval(task_factory: Any) -> None:
    """A single approving critic review must satisfy quorum approval for a 1-critic panel."""
    task = task_factory(
        reviews=[
            CriticReview(
                critic_role="security",
                decision=ReviewDecision.APPROVE,
                production_ready=True,
                score=95,
            )
        ]
    )
    assert task.is_approved() is True, "Single approving critic must satisfy majority approval"


def test_f2_t1_quorum_strict_majority_multi_critic(task_factory: Any) -> None:
    """Strict majority floor(N/2) + 1 must govern quorum across odd and even panel sizes."""
    # 3 critics: 2 approve -> True
    task_3 = task_factory(
        reviews=[
            CriticReview(
                critic_role="arch", decision=ReviewDecision.APPROVE, score=85, production_ready=True
            ),
            CriticReview(
                critic_role="perf", decision=ReviewDecision.APPROVE, score=90, production_ready=True
            ),
            CriticReview(
                critic_role="style",
                decision=ReviewDecision.REJECT,
                score=50,
                production_ready=False,
            ),
        ]
    )
    assert task_3.is_approved() is True

    # 4 critics: 3 approve -> True
    task_4 = task_factory(
        reviews=[
            CriticReview(
                critic_role="arch", decision=ReviewDecision.APPROVE, score=85, production_ready=True
            ),
            CriticReview(
                critic_role="perf", decision=ReviewDecision.APPROVE, score=90, production_ready=True
            ),
            CriticReview(
                critic_role="doc", decision=ReviewDecision.APPROVE, score=80, production_ready=True
            ),
            CriticReview(
                critic_role="style",
                decision=ReviewDecision.REJECT,
                score=50,
                production_ready=False,
            ),
        ]
    )
    assert task_4.is_approved() is True

    # 5 critics: 3 approve -> True
    task_5 = task_factory(
        reviews=[
            CriticReview(
                critic_role="arch", decision=ReviewDecision.APPROVE, score=85, production_ready=True
            ),
            CriticReview(
                critic_role="perf", decision=ReviewDecision.APPROVE, score=90, production_ready=True
            ),
            CriticReview(
                critic_role="doc", decision=ReviewDecision.APPROVE, score=80, production_ready=True
            ),
            CriticReview(
                critic_role="style",
                decision=ReviewDecision.REJECT,
                score=50,
                production_ready=False,
            ),
            CriticReview(
                critic_role="sec", decision=ReviewDecision.REJECT, score=40, production_ready=False
            ),
        ]
    )
    assert task_5.is_approved() is True


def test_f2_t1_diagnostic_extraction_partial_failure(task_factory: Any) -> None:
    """rejection_reasons() must extract diagnostics when test suite fails even if some tests pass."""
    task = task_factory(
        test_output=TestOutput(
            success=False,
            passed=5,
            total=6,
            stdout="FAILED test_calc.py::test_division_by_zero - ZeroDivisionError",
        )
    )
    reasons = task.rejection_reasons()
    assert any("test_division_by_zero" in r or "[TestFailure]" in r for r in reasons), (
        f"Expected test failure diagnostic in rejection reasons: {reasons}"
    )


def test_f2_t1_fsm_fast_route_transitions(task_factory: Any) -> None:
    """StateMachine must support fast-path transitions GENERATED -> COMPILED and TESTED -> MERGED."""
    task = task_factory(state=TaskState.GENERATED)
    StateMachine.transition(task, TaskState.COMPILED, reason="Fast route compile", agent="router")
    assert task.state == TaskState.COMPILED

    StateMachine.transition(task, TaskState.TESTED, reason="Fast route test", agent="router")
    assert task.state == TaskState.TESTED

    StateMachine.transition(
        task, TaskState.MERGED, reason="Fast route direct merge", agent="router"
    )
    assert task.state == TaskState.MERGED


def test_f2_t1_fsm_escalated_non_terminal() -> None:
    """StateMachine.is_terminal(TaskState.ESCALATED) must return False."""
    assert StateMachine.is_terminal(TaskState.ESCALATED) is False, (
        "ESCALATED state must not be terminal, as it can be resumed by Boss or operator"
    )


@pytest.mark.asyncio
async def test_f2_t1_boss_deadlock_directive_actions(task_factory: Any) -> None:
    """BossAgent.handle_deadlock must reset task.retry_count = 0 on RETRY_WITH_DIRECTIVE."""
    task = task_factory(state=TaskState.DEADLOCK, max_retries=3)
    task.retry_count = 3

    class MockBossRouter:
        async def chat(self, *args: Any, **kwargs: Any) -> LLMResponse:
            return LLMResponse(
                content='{"action": "RETRY_WITH_DIRECTIVE", "directive": "Refactor into smaller functions", "root_cause": "Complexity limit"}',
                model="boss-v1",
                provider="mock",
                prompt_tokens=5,
                completion_tokens=5,
                total_tokens=10,
                finish_reason="stop",
                latency_ms=1.0,
                cost_usd=0.001,
            )

    boss = BossAgent(router=MockBossRouter(), model="boss-v1")
    directive = await boss.handle_deadlock(task)

    assert directive.get("action") == "RETRY_WITH_DIRECTIVE"
    assert task.retry_count == 0, "task.retry_count must be reset to 0 upon Boss retry directive"
    assert task.state == TaskState.ESCALATED
    assert "Refactor" in getattr(task, "boss_override", "")


# ═══════════════════════════════════════════════════════════════════════════════
# Feature Area 3: MergeController & Multi-File Persistence (F3)
# ═══════════════════════════════════════════════════════════════════════════════


def test_f3_t1_multi_file_strict_demarcation_regex() -> None:
    """_parse_multi_file_code must require explicit FILE: markers and ignore ordinary comments."""
    code = (
        "# Regular python comment explaining logic\n"
        "// Regular C++ comment\n"
        "### FILE: pkg/app.py\n"
        "def main():\n"
        "    # another standard comment\n"
        "    return 42\n"
        "# FILE: pkg/utils.py\n"
        "def util(): return 1\n"
    )
    parsed = MergeController._parse_multi_file_code(code, ["pkg/app.py", "pkg/utils.py"])
    assert "pkg/app.py" in parsed
    assert "pkg/utils.py" in parsed
    assert "Regular python comment" not in parsed, (
        "Standard comment must not be parsed as a file target"
    )
    assert len(parsed) == 2


def test_f3_t1_multi_file_target_preservation(task_factory: Any) -> None:
    """_resolve_file_map must preserve all declared target files without dropping secondary targets."""
    task = task_factory(
        target_files=["first.py", "second.py", "third.py"],
        generated_code="def code(): pass",
    )
    mc = MergeController(repo_root=".")
    file_map = mc._resolve_file_map(task)
    assert "first.py" in file_map
    assert "second.py" in file_map
    assert "third.py" in file_map
    assert len(file_map) == 3


@pytest.mark.asyncio
async def test_f3_t1_generated_files_dict_persistence(
    task_factory: Any,
    tmp_path: Path,
) -> None:
    """Task with generated_files dict must be fully persisted to disk upon attempt_merge."""
    code_a = "def hello(): return 'world'\n"
    code_b = "def add(x, y): return x + y\n"
    task = task_factory(
        target_files=["pkg/a.py", "pkg/b.py"],
        generated_files={"pkg/a.py": code_a, "pkg/b.py": code_b},
        state=TaskState.BENCHMARKED,
        reviews=[
            CriticReview(
                critic_role="arch", decision=ReviewDecision.APPROVE, production_ready=True
            ),
            CriticReview(critic_role="sec", decision=ReviewDecision.APPROVE, production_ready=True),
        ],
        compiler_output=CompilerOutput(success=True, exit_code=0),
        test_output=TestOutput(success=True, passed=2, total=2, numeric_passed=True),
    )
    mc = MergeController(repo_root=str(tmp_path))
    await mc.attempt_merge(task)

    assert task.merged is True
    assert (tmp_path / "pkg" / "a.py").read_text(encoding="utf-8") == code_a
    assert (tmp_path / "pkg" / "b.py").read_text(encoding="utf-8") == code_b


@pytest.mark.asyncio
async def test_f3_t1_unit_runner_tmp_root_sandboxing(task_factory: Any) -> None:
    """UnitRunner.run must execute inside tmp_root sandbox without NameError."""
    code = "def answer(): return 42\n"
    task = task_factory(
        target_files=["answer.py"],
        generated_code=code,
    )
    runner = UnitRunner(repo_root=".", timeout=5)
    # Target file has no test file discovered, so it returns skipped/success TestOutput cleanly
    output = await runner.run(task)
    assert isinstance(output, TestOutput)
    assert output.success is True
    assert "No test files found" in output.stdout


@pytest.mark.asyncio
async def test_f3_t1_merge_controller_five_quality_gates(
    task_factory: Any,
    tmp_path: Path,
) -> None:
    """MergeController verifies all 5 quality gates before persisting code and marking MERGED."""
    code = "def compute(n: int) -> int: return n * 2\n"
    task = task_factory(
        target_files=["compute.py"],
        generated_code=code,
        state=TaskState.BENCHMARKED,
        reviews=[
            CriticReview(
                critic_role="arch", decision=ReviewDecision.APPROVE, production_ready=True, score=90
            ),
            CriticReview(
                critic_role="sec", decision=ReviewDecision.APPROVE, production_ready=True, score=90
            ),
        ],
        compiler_output=CompilerOutput(success=True, exit_code=0),
        test_output=TestOutput(success=True, passed=3, total=3, numeric_passed=True),
        benchmark_output=BenchmarkOutput(
            passed=True, latency_ms=10.0, throughput=500.0, baseline_comparison=1.2
        ),
    )
    mc = MergeController(repo_root=str(tmp_path))
    await mc.attempt_merge(task)

    assert task.merged is True
    assert task.state == TaskState.MERGED
    assert (tmp_path / "compute.py").exists()
    assert (tmp_path / "compute.py").read_text(encoding="utf-8") == code


@pytest.mark.asyncio
async def test_f3_t1_force_merge_write_failure_aborts(task_factory: Any, tmp_path: Path) -> None:
    """ForceMergeOperator must abort and leave state unmerged if disk writes fail."""
    task = task_factory(
        target_files=["readonly_dir/output.py"],
        generated_code="print('failed write')",
        state=TaskState.DEADLOCK,
    )

    # Mock merge controller whose _write_files throws IOError
    class FailingMergeController:
        async def _write_files(self, t: Any) -> list[Path]:
            raise OSError("Permission denied: unwriteable disk")

    op = ForceMergeOperator(repo_root=str(tmp_path), merge_controller=FailingMergeController())
    with pytest.raises(RuntimeError, match="failed to write files"):
        await op.force_merge(task, reason="Hotfix override for mission critical repair")

    assert task.merged is False
    assert task.state == TaskState.DEADLOCK


# ═══════════════════════════════════════════════════════════════════════════════
# Feature Area 4: CLI Entrypoints & Offline Mode (F4)
# ═══════════════════════════════════════════════════════════════════════════════


def test_f4_t1_cli_providers_includes_viento_and_all_providers(cli_runner: CliRunner) -> None:
    """CLI providers command must list providers including viento."""
    result = cli_runner.invoke(cli_app, ["providers"])
    assert result.exit_code == 0
    output = result.output.lower()
    for provider in ("openai", "anthropic", "gemini", "viento", "local"):
        assert provider in output, f"Provider {provider} missing from providers table"


def test_f4_t1_cli_status_displays_active_tasks(
    cli_runner: CliRunner,
    task_factory: Any,
    isolated_checkpoints: Path,
) -> None:
    """CLI status command must list active tasks with their status and IDs."""
    from aiswarm.core.checkpoint import save_task

    task = task_factory(title="Kernel optimizer", state=TaskState.GENERATED)
    save_task(task)

    result = cli_runner.invoke(cli_app, ["status"])
    assert result.exit_code == 0
    assert task.task_id in result.output or "Kernel optimizer" in result.output


def test_f4_t1_cli_cancel_transitions_task(
    cli_runner: CliRunner,
    task_factory: Any,
    isolated_checkpoints: Path,
) -> None:
    """CLI cancel command must transition non-terminal task to CANCELLED."""
    from aiswarm.core.checkpoint import load_task, save_task

    task = task_factory(title="Long task", state=TaskState.PROMPTED)
    save_task(task)

    result = cli_runner.invoke(cli_app, ["cancel", task.task_id])
    assert result.exit_code == 0
    updated = load_task(task.task_id)
    assert updated is not None
    assert updated.state == TaskState.CANCELLED


def test_f4_t1_cli_review_displays_critic_table(
    cli_runner: CliRunner,
    task_factory: Any,
    isolated_checkpoints: Path,
) -> None:
    """CLI review command must display table of critic decisions and scores."""
    from aiswarm.core.checkpoint import save_task

    task = task_factory(
        title="Reviewed task",
        state=TaskState.REVIEWED,
        reviews=[
            CriticReview(
                critic_role="architecture",
                decision=ReviewDecision.APPROVE,
                score=88,
                production_ready=True,
            ),
            CriticReview(
                critic_role="security",
                decision=ReviewDecision.REJECT,
                score=45,
                production_ready=False,
                fatal_flaw="SQL injection",
            ),
        ],
    )
    save_task(task)

    result = cli_runner.invoke(cli_app, ["review", task.task_id])
    assert result.exit_code == 0
    assert "architecture" in result.output
    assert "APPROVE" in result.output
    assert "security" in result.output


def test_f4_t1_cli_direct_offline_mode_fast_exit(cli_runner: CliRunner, isolated_env: Any) -> None:
    """CLI direct command in offline mode must terminate cleanly under 3 seconds without hanging."""
    isolated_env.pop("OPENAI_API_KEY", None)
    isolated_env.pop("VIENTO_API_KEY", None)
    isolated_env.pop("ANTHROPIC_API_KEY", None)

    t0 = time.monotonic()
    result = cli_runner.invoke(cli_app, ["direct", "ping"])
    elapsed = time.monotonic() - t0

    assert elapsed < 3.0, f"CLI direct command hung for {elapsed:.2f}s instead of fast failing"
    assert result.exit_code in (0, 1), f"Unexpected exit code {result.exit_code}"


# ═══════════════════════════════════════════════════════════════════════════════
# Feature Area 5: LocalWorker & Runtime Execution (F5)
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_f5_t1_local_worker_python_compilation_success() -> None:
    """LocalWorker executes Python syntax compilation successfully."""
    payload = JobPayload(
        task_id="t_py_1",
        code="def solve(x: int) -> int:\n    return x + 42\n",
        language="python",
    )
    worker = LocalWorker(timeout=10)
    res = await worker.execute(payload)
    assert res["compile_success"] is True
    assert res["compile_stderr"] == ""


@pytest.mark.asyncio
async def test_f5_t1_local_worker_cross_platform_echo_fix() -> None:
    """LocalWorker non-Python step on Windows must not fail with WinError 2 (missing echo)."""
    payload = JobPayload(
        task_id="t_non_py_1",
        code="// C++ code",
        language="cpp",
        test_command=None,
    )
    worker = LocalWorker(timeout=10)
    res = await worker.execute(payload)
    assert "WinError 2" not in res["compile_stderr"]
    assert res["compile_success"] is True


@pytest.mark.asyncio
async def test_f5_t1_local_worker_utf8_encoding_safety() -> None:
    """LocalWorker safely handles code payloads containing non-ASCII / Unicode / emojis."""
    unicode_code = (
        "# 🚀 Testing UTF-8 code execution: π, α, café, こんにちは, ñoño\nmessage: str = '🚀'\n"
    )
    payload = JobPayload(task_id="t_utf8_1", code=unicode_code, language="python")
    worker = LocalWorker(timeout=10)
    res = await worker.execute(payload)
    assert res["compile_success"] is True
    assert "UnicodeEncodeError" not in res["compile_stderr"]


@pytest.mark.asyncio
async def test_f5_t1_orchestrator_get_task_hydrates_from_task_store(task_factory: Any) -> None:
    """Orchestrator.get_task must hydrate from _task_store when task is not in local memory."""

    class MockTaskStore:
        def __init__(self) -> None:
            self.tasks: dict[str, Task] = {}

        async def get(self, task_id: str) -> Task | None:
            return self.tasks.get(task_id)

        async def save(self, task: Task) -> None:
            self.tasks[task.task_id] = task

    store = MockTaskStore()
    stored_task = task_factory(title="Store task", state=TaskState.PROMPTED)
    await store.save(stored_task)

    orc = Orchestrator()
    orc._task_store = store
    # Internal in-memory _tasks is initially empty
    retrieved = await orc.get_task(stored_task.task_id)
    assert retrieved is not None
    assert retrieved.task_id == stored_task.task_id
    assert retrieved.title == "Store task"


def test_f5_t1_governor_budget_tracking_and_admission() -> None:
    """EngineeringGovernor tracks spend and approves tasks within session budget."""
    gov = EngineeringGovernor(max_session_budget_usd=10.0, max_daily_budget_usd=50.0)
    gov.record_spend(3.50)
    admitted = gov.check_task_admission({"task_id": "t1", "estimated_cost_usd": 2.00})
    assert admitted is True
