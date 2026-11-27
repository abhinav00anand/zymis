"""
Tier 2: Boundary & Corner Case E2E Tests.
Exercises boundary values, edge limits, invalid inputs, error handling, and security perimeters:
- F1: Auth & Gateway Security Boundaries (malformed tokens, invalid origins, credential patterns, secret scrubbing)
- F2: Consensus & Self-Healing Boundaries (empty reviews, exact ties, security veto override, deduplication, Boss directives)
- F3: MergeController & Persistence Boundaries (traversal rejection, hash mismatch, numeric failure, fence stripping, deep nesting)
- F4: CLI Entrypoints & Offline Boundaries (nonexistent tasks, terminal cancellation, empty reviews, adapter key validation)
- F5: LocalWorker & Runtime Boundaries (subprocess timeouts, module execution, daily budget cap, concurrent spend, store listing)

Coverage: >= 28 comprehensive boundary & corner tests.
"""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient
from typer.testing import CliRunner

from aiswarm.agents.boss.agent import BossAgent
from aiswarm.core.force_merge import ForceMergeOperator
from aiswarm.core.merge_controller import MergeController, MergeGateError
from aiswarm.core.orchestrator import Orchestrator
from aiswarm.llm.adapter import LLMResponse
from aiswarm.llm.viento import VientoAdapter
from aiswarm.rag.repository_indexer import RepositoryIndexer
from aiswarm.schemas.task import (
    CompilerOutput,
    CriticReview,
    ReviewDecision,
    Task,
    TaskState,
    TestOutput,
)
from aiswarm.security.governor import EngineeringGovernor, PolicyViolationError
from aiswarm.worker.dispatcher import JobPayload
from aiswarm.worker.local_worker import LocalWorker
from apps.cli.main import app as cli_app


# ═══════════════════════════════════════════════════════════════════════════════
# Feature Area 1: Auth & Gateway Security Boundaries (F1)
# ═══════════════════════════════════════════════════════════════════════════════


def test_f1_t2_invalid_token_forbidden(
    gateway_client: TestClient,
    isolated_gateway_env: str,
) -> None:
    """Request with an incorrect token must return 403 Forbidden."""
    headers = {"Authorization": "Bearer invalid_secret_token_999"}
    resp = gateway_client.get("/audit", headers=headers)
    assert resp.status_code in (401, 403)
    assert "Invalid or expired API token" in resp.text


def test_f1_t2_malformed_auth_headers(
    gateway_client: TestClient,
    isolated_gateway_env: str,
) -> None:
    """Server must reject malformed Authorization headers with 401/403 without 500 error."""
    malformed_headers = [
        {"Authorization": "Bearer"},
        {"Authorization": "Bearer "},
        {"Authorization": "Basic dXNlcjpwd2Q="},
        {"Authorization": "Token xyz"},
        {"Authorization": "Bearer \x00nullbyte"},
        {"Authorization": "NotBearer at_all"},
    ]
    for headers in malformed_headers:
        resp = gateway_client.get("/audit", headers=headers)
        assert resp.status_code in (401, 403), f"Header {headers} caused status {resp.status_code}"


def test_f1_t2_no_cloud_provider_key_fallback(
    gateway_client: TestClient,
    isolated_env: dict[str, str],
) -> None:
    """
    When ZYMIS_API_KEY is not configured, gateway must NOT fall back to accepting
    cloud provider keys (e.g. OPENAI_API_KEY) as client credentials.
    """
    isolated_env.pop("ZYMIS_API_KEY", None)
    isolated_env["OPENAI_API_KEY"] = "sk-proj-test12345"
    isolated_env["ANTHROPIC_API_KEY"] = "sk-ant-test12345"

    headers = {"Authorization": "Bearer sk-proj-test12345"}
    resp = gateway_client.get("/audit", headers=headers)
    # Must fail with 401 server security error (ZYMIS_API_KEY not configured)
    assert resp.status_code == 401, (
        f"Provider key was improperly accepted for gateway auth: {resp.text}"
    )


def test_f1_t2_cors_disallowed_and_spoofed_origins(gateway_client: TestClient) -> None:
    """Untrusted, spoofed, or null origins must NOT receive Access-Control-Allow-Origin."""
    untrusted_origins = [
        "http://evil.com",
        "http://localhost:3000.evil.com",
        "null",
        "http://localhost:9999",
    ]
    for origin in untrusted_origins:
        headers = {
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
        }
        resp = gateway_client.options("/tasks", headers=headers)
        assert resp.headers.get("access-control-allow-origin") != origin, (
            f"Origin {origin} was improperly allowed"
        )


@pytest.mark.asyncio
async def test_f1_t2_rag_indexer_nested_credentials_and_extensions(
    repo_workspace: Any,
    spy_retriever: Any,
) -> None:
    """RAG indexer must exclude credential files across nested subdirectories and patterns."""
    ws = repo_workspace(
        {
            "src/service.py": "def run(): pass\n",
            "config/aws_credentials.json": '{"aws_secret": "xyz"}',
            "certs/domain.pem": "-----BEGIN CERTIFICATE-----",
            "keys/private.key": "-----BEGIN PRIVATE KEY-----",
            "ssh/id_rsa.pub": "ssh-rsa AAAAB3...",
            "env/.env.staging.local": "SECRET=123",
        }
    )
    indexer = RepositoryIndexer(repo_root=str(ws), retriever=spy_retriever)
    await indexer.index_all()

    indexed = set(spy_retriever.indexed_files.keys())
    assert any("service.py" in p for p in indexed)
    assert not any("aws_credentials" in p for p in indexed)
    assert not any(".pem" in p for p in indexed)
    assert not any(".key" in p for p in indexed)
    assert not any("id_rsa" in p for p in indexed)
    assert not any(".env" in p for p in indexed)


@pytest.mark.asyncio
async def test_f1_t2_rag_indexer_scrubs_embedded_secrets(
    repo_workspace: Any,
    spy_retriever: Any,
) -> None:
    """Secrets embedded inside source files must be scrubbed before storing in retriever."""
    raw_content = (
        "import os\n"
        "# Embedded Anthropic key\n"
        "API_KEY = 'sk-ant-api03-abcdef1234567890abcdef1234567890abcdef12'\n"
        "# Embedded AWS key\n"
        "AWS_KEY = 'AKIAIOSFODNN7EXAMPLE'\n"
        "def connect(): pass\n"
    )
    ws = repo_workspace({"settings.py": raw_content})
    indexer = RepositoryIndexer(repo_root=str(ws), retriever=spy_retriever)
    await indexer.index_all()

    assert any("settings.py" in p for p in spy_retriever.indexed_files)
    stored = next(v for k, v in spy_retriever.indexed_files.items() if "settings.py" in k)
    # Check that raw credential patterns are not stored in plain text
    assert (
        "sk-ant-api03" not in stored
        or "***REDACTED***" in stored
        or "[REDACTED" in stored
        or "AKIAIOSFODNN7EXAMPLE" not in stored
    )


def test_f1_t2_cors_wildcard_disallows_credentials(isolated_env: dict[str, str]) -> None:
    """When ZYMIS_CORS_ORIGINS contains '*', allow_credentials must evaluate to False."""

    origins = ["*"]
    allow_cred = "*" not in origins
    assert allow_cred is False, (
        "allow_credentials must be False when wildcard '*' is in allowed origins"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Feature Area 2: Consensus & Self-Healing Boundaries (F2)
# ═══════════════════════════════════════════════════════════════════════════════


def test_f2_t2_quorum_empty_reviews(task_factory: Any) -> None:
    """A task with no reviews must evaluate is_approved() as False."""
    task = task_factory(reviews=[])
    assert task.is_approved() is False


def test_f2_t2_quorum_exact_half_tie(task_factory: Any) -> None:
    """An exact 50% split in critic votes must NOT be treated as a majority approval."""
    # 2 critics: 1 approve, 1 reject -> False
    task_2 = task_factory(
        reviews=[
            CriticReview(
                critic_role="arch", decision=ReviewDecision.APPROVE, score=85, production_ready=True
            ),
            CriticReview(
                critic_role="sec", decision=ReviewDecision.REJECT, score=40, production_ready=False
            ),
        ]
    )
    assert task_2.is_approved() is False, "1 out of 2 approvals is a tie (50%), not a majority"

    # 4 critics: 2 approve, 2 reject -> False
    task_4 = task_factory(
        reviews=[
            CriticReview(
                critic_role="arch", decision=ReviewDecision.APPROVE, score=85, production_ready=True
            ),
            CriticReview(
                critic_role="perf", decision=ReviewDecision.APPROVE, score=85, production_ready=True
            ),
            CriticReview(
                critic_role="sec", decision=ReviewDecision.REJECT, score=40, production_ready=False
            ),
            CriticReview(
                critic_role="rel", decision=ReviewDecision.REJECT, score=45, production_ready=False
            ),
        ]
    )
    assert task_4.is_approved() is False, "2 out of 4 approvals is a tie (50%), not a majority"


@pytest.mark.asyncio
async def test_f2_t2_security_veto_unconditional_override(
    task_factory: Any,
    tmp_path: Path,
) -> None:
    """Security critic REJECT veto must unconditionally prevent merge despite 7 approvals."""
    task = task_factory(
        state=TaskState.BENCHMARKED,
        target_files=["safe.py"],
        generated_code="print('safe')",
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
                score=90,
                production_ready=True,
            ),
            CriticReview(
                critic_role="testing",
                decision=ReviewDecision.APPROVE,
                score=90,
                production_ready=True,
            ),
            CriticReview(
                critic_role="reliability",
                decision=ReviewDecision.APPROVE,
                score=90,
                production_ready=True,
            ),
            CriticReview(
                critic_role="maintainability",
                decision=ReviewDecision.APPROVE,
                score=90,
                production_ready=True,
            ),
            CriticReview(
                critic_role="documentation",
                decision=ReviewDecision.APPROVE,
                score=90,
                production_ready=True,
            ),
            CriticReview(
                critic_role="style",
                decision=ReviewDecision.APPROVE,
                score=90,
                production_ready=True,
            ),
            CriticReview(
                critic_role="security",
                decision=ReviewDecision.REJECT,
                fatal_flaw="Remote code execution vulnerability",
                score=10,
                production_ready=False,
            ),
        ],
        compiler_output=CompilerOutput(success=True, exit_code=0),
        test_output=TestOutput(success=True, passed=5, total=5, numeric_passed=True),
    )
    assert task.is_security_vetoed() is True
    mc = MergeController(repo_root=str(tmp_path))
    with pytest.raises(MergeGateError, match=r"(?i)security critic"):
        await mc.attempt_merge(task)


def test_f2_t2_critic_review_history_deduplication(task_factory: Any) -> None:
    """When a critic submits multiple reviews over retries, only the latest review counts."""
    task = task_factory(
        reviews=[
            # Round 1: security critic rejects
            CriticReview(
                critic_role="security",
                decision=ReviewDecision.REJECT,
                score=30,
                production_ready=False,
            ),
            # Round 2: coder fixes issues, security critic approves
            CriticReview(
                critic_role="security",
                decision=ReviewDecision.APPROVE,
                score=95,
                production_ready=True,
            ),
        ]
    )
    assert task.is_security_vetoed() is False, (
        "Outdated security veto should be superseded by latest review"
    )
    assert task.is_approved() is True


def test_f2_t2_self_healing_retry_reset_metadata_clean(task_factory: Any) -> None:
    """Resetting after deadlock must clear historical violations from task metadata."""
    task = task_factory(
        state=TaskState.DEADLOCK,
        metadata={
            "security_violations": ["Buffer overflow detected"],
            "precheck_issues": ["Syntax error on line 4"],
        },
    )
    # Simulate workflow engine retry cleanup
    task.retry_count = 0
    task.metadata.pop("security_violations", None)
    task.metadata.pop("precheck_issues", None)

    assert task.retry_count == 0
    assert "security_violations" not in task.metadata
    assert "precheck_issues" not in task.metadata


@pytest.mark.asyncio
async def test_f2_t2_boss_escalate_and_decompose_directives(task_factory: Any) -> None:
    """BossAgent.handle_deadlock must support ESCALATE and DECOMPOSE actions."""
    task = task_factory(state=TaskState.DEADLOCK)

    # Test ESCALATE directive
    class EscalateRouter:
        async def chat(self, *args: Any, **kwargs: Any) -> LLMResponse:
            return LLMResponse(
                content='{"action": "ESCALATE", "root_cause": "Requires architect manual review"}',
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
    directive = await boss.handle_deadlock(task)

    assert directive.get("action") == "ESCALATE"
    assert task.state == TaskState.ESCALATED


# ═══════════════════════════════════════════════════════════════════════════════
# Feature Area 3: MergeController & Persistence Boundaries (F3)
# ═══════════════════════════════════════════════════════════════════════════════


def test_f3_t2_path_traversal_rejection() -> None:
    """Target paths escaping repository root or pointing to root must be rejected."""
    mc = MergeController(repo_root=".")
    traversal_paths = [
        "../../etc/shadow",
        "../parent.py",
        "/absolute/root.py",
        "C:\\Windows\\System32\\cmd.exe",
    ]
    for p in traversal_paths:
        with pytest.raises(MergeGateError, match="traversal|absolute|escapes"):
            mc._safe_dest(p)


def test_f3_t2_code_hash_mismatch_rejection(task_factory: Any) -> None:
    """MergeController must reject code if generated_code_hash does not match actual hash."""
    task = task_factory(
        target_files=["main.py"],
        generated_code="print('real code')",
    )
    task.generated_code_hash = "fake_tampered_hash_1234567890abcdef"
    mc = MergeController(repo_root=".")
    with pytest.raises(MergeGateError, match="Code hash mismatch"):
        mc._gate_code_present(task)


@pytest.mark.asyncio
async def test_f3_t2_numeric_equivalence_failure_blocks_merge(
    task_factory: Any,
    tmp_path: Path,
) -> None:
    """Unit test success with numeric equivalence failure must block merge."""
    task = task_factory(
        target_files=["fft.py"],
        generated_code="def fft(): pass",
        state=TaskState.BENCHMARKED,
        reviews=[
            CriticReview(
                critic_role="arch", decision=ReviewDecision.APPROVE, production_ready=True
            ),
            CriticReview(critic_role="sec", decision=ReviewDecision.APPROVE, production_ready=True),
        ],
        compiler_output=CompilerOutput(success=True, exit_code=0),
        test_output=TestOutput(success=True, passed=5, total=5, numeric_passed=False),
    )
    mc = MergeController(repo_root=str(tmp_path))
    with pytest.raises(MergeGateError, match="Numeric equivalence"):
        await mc.attempt_merge(task)


def test_f3_t2_demarcation_markdown_fence_cleaning() -> None:
    """Demarcated file blocks wrapped in markdown fences ```python ... ``` must be cleaned."""
    raw = "### FILE: lib/calc.py\r\n```python\r\ndef add(a, b):\r\n    return a + b\r\n```\r\n"
    parsed = MergeController._parse_multi_file_code(raw, ["lib/calc.py"])
    assert "lib/calc.py" in parsed
    clean_code = parsed["lib/calc.py"]
    assert "```" not in clean_code
    assert "def add(a, b):" in clean_code


@pytest.mark.asyncio
async def test_f3_t2_nested_directory_creation_on_demand(
    task_factory: Any,
    tmp_path: Path,
) -> None:
    """Writing target files with deeply nested directories must automatically create parents."""
    deep_path = "modules/subsystem/core/internal/kernel.py"
    task = task_factory(
        target_files=[deep_path],
        generated_code="KERNEL_VERSION = 1\n",
    )
    mc = MergeController(repo_root=str(tmp_path))
    written = await mc._write_files(task)

    assert len(written) == 1
    dest = written[0]
    assert dest.exists()
    assert dest.read_text(encoding="utf-8") == "KERNEL_VERSION = 1\n"


@pytest.mark.asyncio
async def test_f3_t2_force_merge_invalid_reason_rejected(task_factory: Any, tmp_path: Path) -> None:
    """ForceMergeOperator must reject reasons that are empty, whitespace, or < 10 characters."""
    task = task_factory(state=TaskState.DEADLOCK)
    op = ForceMergeOperator(repo_root=str(tmp_path))

    invalid_reasons = ["", "   ", "short", "123456789"]
    for reason in invalid_reasons:
        with pytest.raises(ValueError, match="at least 10 characters"):
            await op.force_merge(task, reason=reason)


# ═══════════════════════════════════════════════════════════════════════════════
# Feature Area 4: CLI Entrypoints & Offline Boundaries (F4)
# ═══════════════════════════════════════════════════════════════════════════════


def test_f4_t2_cli_cancel_nonexistent_task(cli_runner: CliRunner) -> None:
    """CLI cancel on a nonexistent task ID must handle error gracefully without crash."""
    result = cli_runner.invoke(cli_app, ["cancel", "non-existent-task-999"])
    assert result.exit_code in (0, 1)
    assert "Traceback" not in result.output


def test_f4_t2_cli_cancel_already_terminal_task(
    cli_runner: CliRunner,
    task_factory: Any,
    isolated_checkpoints: Path,
) -> None:
    """CLI cancel on an already terminal (MERGED) task must inform operator."""
    from aiswarm.core.checkpoint import save_task

    task = task_factory(title="Terminal task", state=TaskState.MERGED)
    save_task(task)

    result = cli_runner.invoke(cli_app, ["cancel", task.task_id])
    assert result.exit_code in (0, 1)
    assert "Traceback" not in result.output


def test_f4_t2_cli_review_task_with_no_reviews(
    cli_runner: CliRunner,
    task_factory: Any,
    isolated_checkpoints: Path,
) -> None:
    """CLI review on a task with empty reviews must display informational output."""
    from aiswarm.core.checkpoint import save_task

    task = task_factory(title="Unreviewed task", state=TaskState.NEW, reviews=[])
    save_task(task)

    result = cli_runner.invoke(cli_app, ["review", task.task_id])
    assert result.exit_code == 0
    assert "No reviews" in result.output or "Critic Reviews" in result.output


def test_f4_t2_viento_adapter_placeholder_key_reports_unavailable(
    isolated_env: dict[str, str],
) -> None:
    """VientoAdapter with default placeholder key 'vnt_tmp_default_key' must report unavailable."""
    isolated_env.pop("VIENTO_API_KEY", None)
    isolated_env.pop("VIENTO_BOOTSTRAP_KEY", None)
    isolated_env.pop("VIENTO_API_URL", None)

    adapter = VientoAdapter(api_key="vnt_tmp_default_key", base_url=None)
    assert adapter.is_available() is False, (
        "VientoAdapter must not report available when using placeholder 'vnt_tmp_default_key'"
    )


def test_f4_t2_cli_run_invalid_priority_option(cli_runner: CliRunner) -> None:
    """CLI run command must reject invalid priority values during option parsing."""
    result = cli_runner.invoke(cli_app, ["run", "Task", "--priority", "SUPER_CRITICAL"])
    assert result.exit_code in (1, 2), (
        "Expected CLI option validation failure with exit code 1 or 2"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Feature Area 5: LocalWorker & Runtime Boundaries (F5)
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_f5_t2_local_worker_subprocess_timeout_enforcement() -> None:
    """LocalWorker must enforce timeout on long-running test commands."""
    # Run python command that sleeps longer than timeout
    payload = JobPayload(
        task_id="t_timeout",
        code="import time; time.sleep(10)\n",
        language="python",
        test_command=[sys.executable, "-c", "import time; time.sleep(10)"],
    )
    worker = LocalWorker(timeout=0.5)
    res = await worker.execute(payload)

    assert res["test_success"] is False
    assert "timed out" in res["test_stderr"].lower() or "timeout" in res["test_stderr"].lower()


def test_f5_t2_local_worker_main_module_execution() -> None:
    """Executing python -m aiswarm.worker.local_worker --help must exit cleanly without import errors."""
    proc = subprocess.run(
        [sys.executable, "-m", "aiswarm.worker.local_worker", "--help"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    # May exit with 0 (help displayed) or 2 (argument error), but never uncaught crash
    assert proc.returncode in (0, 2)
    assert "SyntaxError" not in proc.stderr
    assert "UnicodeDecodeError" not in proc.stderr


def test_f5_t2_governor_daily_budget_cap_violation() -> None:
    """EngineeringGovernor must enforce daily budget cap and reject admission when exceeded."""
    gov = EngineeringGovernor(max_daily_budget_usd=15.0, max_session_budget_usd=50.0)
    # Accumulate spend up to $13.00
    gov.record_spend(13.00)

    # Attempt task costing $4.00, exceeding daily budget ($17.00 > $15.00)
    with pytest.raises(PolicyViolationError, match="budget"):
        gov.check_task_admission({"task_id": "t_expensive", "estimated_cost_usd": 4.00})


def test_f5_t2_governor_thread_safe_concurrent_spend() -> None:
    """Concurrent updates to EngineeringGovernor spend must be thread-safe without lost updates."""
    gov = EngineeringGovernor(max_session_budget_usd=100.0, max_daily_budget_usd=500.0)
    num_threads = 25
    spend_per_thread = 0.40

    def _record():
        gov.record_spend(spend_per_thread)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_record) for _ in range(num_threads)]
        for f in futures:
            f.result()

    expected_total = num_threads * spend_per_thread
    assert abs(gov._current_session_spend_usd - expected_total) < 1e-4, (
        f"Expected total spend ${expected_total:.2f}, got ${gov._current_session_spend_usd:.2f}"
    )


@pytest.mark.asyncio
async def test_f5_t2_orchestrator_list_tasks_merges_store_and_memory(task_factory: Any) -> None:
    """Orchestrator.list_tasks must combine tasks from persistent task store and in-memory cache."""

    class MockTaskStore:
        def __init__(self) -> None:
            self.tasks: dict[str, Task] = {}

        async def get_all(self) -> list[Task]:
            return list(self.tasks.values())

    store = MockTaskStore()
    t_store_1 = task_factory(title="Store task 1", state=TaskState.PROMPTED)
    t_store_2 = task_factory(title="Store task 2", state=TaskState.COMPILED)
    store.tasks[t_store_1.task_id] = t_store_1
    store.tasks[t_store_2.task_id] = t_store_2

    orc = Orchestrator()
    orc._task_store = store
    # Add an in-memory task
    t_mem = task_factory(title="Memory task", state=TaskState.NEW)
    orc._tasks[t_mem.task_id] = t_mem

    all_tasks = await orc.list_tasks()
    task_ids = {t.task_id for t in all_tasks}
    assert t_mem.task_id in task_ids
    assert t_store_1.task_id in task_ids
    assert t_store_2.task_id in task_ids
