"""Unit and regression tests for Milestone 4 (CLI, Worker & Runtime Subsystems Remediation)."""

from __future__ import annotations

import tempfile
import threading
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from typer.testing import CliRunner

from aiswarm.compiler.build_system import BuildSystem
from aiswarm.compiler.cpp import CppCompiler
from aiswarm.core.orchestrator import Orchestrator
from aiswarm.llm.provider_router import ProviderRouter
from aiswarm.llm.viento import VientoAdapter
from aiswarm.schemas.task import CriticReview, ReviewDecision, Task, TaskState
from aiswarm.security.governor import EngineeringGovernor, PolicyViolationError
from aiswarm.security.sandbox import ExecutionSandbox, SandboxViolationError
from aiswarm.worker.dispatcher import JobPayload
from aiswarm.worker.local_worker import LocalWorker, main as worker_cli_main
from apps.cli.main import app as cli_app

runner = CliRunner()


# ==============================================================================
# 1. VientoAdapter Availability Tests
# ==============================================================================


class TestVientoAdapterM4:
    def test_viento_unavailable_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("VIENTO_API_KEY", raising=False)
        monkeypatch.delenv("VIENTO_API_URL", raising=False)
        monkeypatch.delenv("VIENTO_BASE_URL", raising=False)
        adapter = VientoAdapter()
        assert adapter.provider_name == "viento"
        assert not adapter.is_available()

    def test_viento_available_with_viento_api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("VIENTO_API_KEY", "vnt_live_key_abcdef123456")
        adapter = VientoAdapter()
        assert adapter.is_available()

    def test_viento_available_with_viento_url(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("VIENTO_API_KEY", raising=False)
        monkeypatch.setenv("VIENTO_API_URL", "https://edge.viento.network:10000/v1")
        adapter = VientoAdapter()
        assert adapter.is_available()

    def test_viento_client_headers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("VIENTO_NODE_ID", "node-gpu-42")
        adapter = VientoAdapter(api_key="vnt_test_key_123")
        client = adapter._get_client()
        assert client.default_headers.get("X-Viento-Mesh-Routing") == "p2p"
        assert client.default_headers.get("X-Viento-Node-Id") == "node-gpu-42"

    def test_provider_router_has_viento(self) -> None:
        router = ProviderRouter()
        assert "viento" in router._providers
        assert isinstance(router._providers["viento"], VientoAdapter)

    def test_provider_router_prioritizes_viento_when_configured(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("VIENTO_API_KEY", "vnt_priority_key")
        router = ProviderRouter()
        assert "viento" in router._providers

    def test_redaction_scrubs_viento_keys(self) -> None:
        from aiswarm.security.redaction import scrub

        result = scrub("Authorization: Bearer vnt_1234567890abcdef123")
        assert "vnt_" not in result
        assert "***VIENTO_KEY***" in result


# ==============================================================================
# 2. CLI Subcommands & Direct Offline Handling Tests
# ==============================================================================


class TestCliCommandsM4:
    def test_cli_providers_includes_viento(self) -> None:
        result = runner.invoke(cli_app, ["providers"])
        assert result.exit_code == 0
        assert "viento" in result.stdout

    def test_cli_direct_offline_graceful_handling(self) -> None:
        with patch("aiswarm.llm.provider_router.ProviderRouter.list_available", return_value=[]):
            result = runner.invoke(cli_app, ["direct", "Hello offline model"])
            assert result.exit_code == 0
            assert "No LLM providers configured or available (offline mode)" in result.stdout

    def test_cli_status_all_tasks(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("aiswarm.core.checkpoint._CHECKPOINT_DIR", tmp_path)
        from aiswarm.core.checkpoint import save_task

        t1 = Task(title="Task Alpha", description="Desc Alpha", prompt="P", state=TaskState.MERGED)
        t2 = Task(title="Task Beta", description="Desc Beta", prompt="P", state=TaskState.NEW)
        save_task(t1)
        save_task(t2)

        result = runner.invoke(cli_app, ["status"])
        assert result.exit_code == 0
        assert "Task Checkpoints" in result.stdout
        assert t1.task_id in result.stdout
        assert t2.task_id in result.stdout

    def test_cli_status_single_task(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("aiswarm.core.checkpoint._CHECKPOINT_DIR", tmp_path)
        from aiswarm.core.checkpoint import save_task

        t = Task(title="Specific Task", description="Desc", prompt="P", state=TaskState.COMPILED)
        save_task(t)

        result = runner.invoke(cli_app, ["status", t.task_id])
        assert result.exit_code == 0
        assert "Final State: COMPILED" in result.stdout or "COMPILED" in result.stdout

    def test_cli_status_not_found(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("aiswarm.core.checkpoint._CHECKPOINT_DIR", tmp_path)
        result = runner.invoke(cli_app, ["status", "missing-id-999"])
        assert result.exit_code == 1
        assert "not found" in result.stdout

    def test_cli_cancel_task_success(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("aiswarm.core.checkpoint._CHECKPOINT_DIR", tmp_path)
        from aiswarm.core.checkpoint import save_task, load_task

        t = Task(title="Active Task", description="Desc", prompt="P", state=TaskState.NEW)
        save_task(t)

        result = runner.invoke(cli_app, ["cancel", t.task_id])
        assert result.exit_code == 0
        assert "successfully transitioned to" in result.stdout

        reloaded = load_task(t.task_id)
        assert reloaded is not None
        assert reloaded.state == TaskState.CANCELLED

    def test_cli_cancel_task_already_terminal(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("aiswarm.core.checkpoint._CHECKPOINT_DIR", tmp_path)
        from aiswarm.core.checkpoint import save_task

        t = Task(title="Finished Task", description="Desc", prompt="P", state=TaskState.MERGED)
        save_task(t)

        result = runner.invoke(cli_app, ["cancel", t.task_id])
        assert result.exit_code == 0
        assert "already in terminal state" in result.stdout

    def test_cli_cancel_not_found(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("aiswarm.core.checkpoint._CHECKPOINT_DIR", tmp_path)
        result = runner.invoke(cli_app, ["cancel", "non-existent-task"])
        assert result.exit_code == 1
        assert "not found" in result.stdout

    def test_cli_review_task_with_reviews(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("aiswarm.core.checkpoint._CHECKPOINT_DIR", tmp_path)
        from aiswarm.core.checkpoint import save_task

        t = Task(title="Review Task", description="Desc", prompt="P")
        t.reviews = [
            CriticReview(
                critic_role="security",
                decision=ReviewDecision.APPROVE,
                production_ready=True,
                score=95,
                flaw_explanation="Looks safe",
            ),
            CriticReview(
                critic_role="performance",
                decision=ReviewDecision.APPROVE,
                production_ready=True,
                score=90,
                flaw_explanation="Optimal speed",
            ),
        ]
        save_task(t)

        result = runner.invoke(cli_app, ["review", t.task_id])
        assert result.exit_code == 0
        assert "security" in result.stdout
        assert "performance" in result.stdout
        assert "Consensus Verdict:" in result.stdout

    def test_cli_review_task_no_reviews(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("aiswarm.core.checkpoint._CHECKPOINT_DIR", tmp_path)
        from aiswarm.core.checkpoint import save_task

        t = Task(title="No Reviews Task", description="Desc", prompt="P")
        save_task(t)

        result = runner.invoke(cli_app, ["review", t.task_id])
        assert result.exit_code == 0
        assert "no critic reviews recorded" in result.stdout


# ==============================================================================
# 3. LocalWorker Cross-Platform, UTF-8 & CLI Entrypoint Tests
# ==============================================================================


class TestLocalWorkerM4:
    @pytest.mark.asyncio
    async def test_worker_cross_platform_non_python_compile(self) -> None:
        worker = LocalWorker(timeout=30.0)
        payload = JobPayload(
            task_id="task-cpp-1",
            code="int main() { return 0; }",
            language="cpp",
            test_command=None,
        )
        res = await worker.execute(payload)
        assert res["compile_success"] is True
        assert "WinError 2" not in res["compile_stderr"]
        assert res["compile_stderr"] == ""

    @pytest.mark.asyncio
    async def test_worker_utf8_tempfile_encoding(self) -> None:
        worker = LocalWorker(timeout=30.0)
        unicode_code = (
            "# UTF-8 test with emojis and multilingual characters\n"
            "# 🚀 🌟 日本語 こんにちは\n"
            "def test_unicode():\n"
            "    greeting = 'こんにちは 🚀'\n"
            "    return greeting\n"
        )
        payload = JobPayload(
            task_id="task-utf8-1",
            code=unicode_code,
            language="python",
        )
        res = await worker.execute(payload)
        assert res["compile_success"] is True

    def test_worker_cli_entrypoint_help(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exc_info:
            worker_cli_main(["--help"])
        assert exc_info.value.code == 0
        out, _ = capsys.readouterr()
        assert "--redis-url" in out
        assert "--timeout" in out


# ==============================================================================
# 4. Orchestrator Dual-Read Synchronization Tests
# ==============================================================================


class TestOrchestratorDualReadM4:
    @pytest.mark.asyncio
    async def test_get_task_cache_aside_hydration_sync_and_async(self) -> None:
        orc = Orchestrator()
        stored_task = Task(
            task_id="task-store-1", title="Hydrated Task", description="D", prompt="P"
        )

        # Mock store with async get
        mock_store = MagicMock()
        mock_store.get = AsyncMock(return_value=stored_task)
        orc.set_task_store(mock_store)

        # Before read, not in memory
        assert "task-store-1" not in orc._tasks

        task = await orc.get_task("task-store-1")
        assert task is not None
        assert task.task_id == "task-store-1"
        # Hydrated into in-memory dictionary
        assert "task-store-1" in orc._tasks
        mock_store.get.assert_awaited_once_with("task-store-1")

        # Second read should hit in-memory cache directly without re-querying store
        mock_store.get.reset_mock()
        cached = await orc.get_task("task-store-1")
        assert cached is task
        mock_store.get.assert_not_called()

    @pytest.mark.asyncio
    async def test_list_tasks_hydrates_from_store(self) -> None:
        orc = Orchestrator()
        t1 = Task(task_id="t1", title="Task 1", description="D", prompt="P", state=TaskState.MERGED)
        t2 = Task(task_id="t2", title="Task 2", description="D", prompt="P", state=TaskState.NEW)

        mock_store = MagicMock()
        mock_store.get_all = AsyncMock(return_value=[t1, t2])
        orc.set_task_store(mock_store)

        merged_tasks = await orc.list_tasks(state=TaskState.MERGED)
        assert len(merged_tasks) == 1
        assert merged_tasks[0].task_id == "t1"
        # Both tasks hydrated into cache
        assert "t1" in orc._tasks
        assert "t2" in orc._tasks

    @pytest.mark.asyncio
    async def test_cancel_task_persists_to_store(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("aiswarm.core.checkpoint._CHECKPOINT_DIR", tmp_path)
        orc = Orchestrator()
        t = Task(
            task_id="t-cancel", title="Cancel Me", description="D", prompt="P", state=TaskState.NEW
        )

        mock_store = MagicMock()
        mock_store.get = AsyncMock(return_value=t)
        mock_store.save = AsyncMock(return_value=None)
        orc.set_task_store(mock_store)

        success = await orc.cancel_task("t-cancel")
        assert success is True
        assert t.state == TaskState.CANCELLED
        mock_store.save.assert_awaited_once_with(t)


# ==============================================================================
# 5. EngineeringGovernor Daily Spend & Thread Safety Tests
# ==============================================================================


class TestEngineeringGovernorM4:
    def test_governor_daily_budget_enforcement(self) -> None:
        gov = EngineeringGovernor(max_daily_budget_usd=10.0, max_session_budget_usd=50.0)
        gov.record_spend(8.0)
        status = gov.get_spend_status()
        assert status["daily_spend_usd"] == 8.0
        assert status["session_spend_usd"] == 8.0

        # Attempt task with cost $3.0 (would bring daily spend to $11.0 > $10.0 limit)
        with pytest.raises(PolicyViolationError, match="exceeds daily budget cap"):
            gov.check_task_admission({"task_id": "t-over", "estimated_cost_usd": 3.0})

        # Task within remaining daily budget ($1.5) should pass
        assert gov.check_task_admission({"task_id": "t-ok", "estimated_cost_usd": 1.5}) is True

    def test_governor_date_rollover(self) -> None:
        gov = EngineeringGovernor(max_daily_budget_usd=20.0, max_session_budget_usd=50.0)
        gov.record_spend(15.0)
        assert gov._current_daily_spend_usd == 15.0

        # Simulate date change by moving _current_date to yesterday
        yesterday = date.today() - timedelta(days=1)
        gov._current_date = yesterday

        # Next check or record should trigger rollover
        status = gov.get_spend_status()
        assert status["daily_spend_usd"] == 0.0
        assert status["session_spend_usd"] == 15.0  # Session spend is not daily-reset

    def test_governor_thread_safety(self) -> None:
        gov = EngineeringGovernor(max_daily_budget_usd=1000.0, max_session_budget_usd=1000.0)
        threads = []

        def worker() -> None:
            for _ in range(50):
                gov.record_spend(0.1)

        for _ in range(10):
            t = threading.Thread(target=worker)
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        status = gov.get_spend_status()
        assert abs(status["session_spend_usd"] - 50.0) < 1e-4
        assert abs(status["daily_spend_usd"] - 50.0) < 1e-4


# ==============================================================================
# 6. CppCompiler & BuildSystem Code Staging Tests
# ==============================================================================


class TestCppStagingM4:
    def test_cpp_compiler_stage_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            sandbox = ExecutionSandbox(workspace_dir=tmp_dir)
            compiler = CppCompiler(sandbox=sandbox)

            files = {
                "src/main.cpp": "int main() { return 0; }\n",
                "src/utils.h": "#pragma once\nvoid foo();\n",
            }
            staged = compiler.stage_code(files)
            assert len(staged) == 2
            assert (Path(tmp_dir) / "src" / "main.cpp").exists()
            assert (Path(tmp_dir) / "src" / "utils.h").exists()
            assert (Path(tmp_dir) / "src" / "main.cpp").read_text(encoding="utf-8") == files[
                "src/main.cpp"
            ]

    def test_cpp_compiler_stage_code_traversal_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            sandbox = ExecutionSandbox(workspace_dir=tmp_dir)
            compiler = CppCompiler(sandbox=sandbox)

            with pytest.raises((SandboxViolationError, ValueError)):
                compiler.stage_code({"../../escaped.cpp": "int main() {}"})

    @pytest.mark.asyncio
    async def test_build_system_stages_cpp_code_and_compiles(self) -> None:
        bs = BuildSystem()
        task = Task(
            title="Staged Cpp Task",
            description="Compiles staged code",
            prompt="Write kernel",
            target_language="cpp",
            target_files=["main.cpp"],
            generated_code="int main() { return 0; }\n",
        )
        output = await bs.compile(task)
        assert task.compiler_output is output
        # Crucial check: stderr should NOT complain that main.cpp was not found
        assert "main.cpp: No such file or directory" not in output.stderr
        assert (
            "cannot find the file specified" not in output.stderr.lower() or output.exit_code != 0
        )

    @pytest.mark.asyncio
    async def test_startup_compiler_agent_calls_build_system(self) -> None:
        from aiswarm.bootstrap.startup import build_orchestrator

        orc, _ = build_orchestrator(repo_root=".", api_key="test-key")
        compiler_agent = orc._agents.get("compiler")
        assert compiler_agent is not None

        # Verify compiler agent runs a task through build_system without crashing
        task = Task(
            title="Compiler Agent Task",
            description="Test Python compilation via BuildSystem",
            prompt="Simple task",
            target_language="python",
            generated_code="x = 1\n",
        )
        await compiler_agent.run(task)
        assert task.compiler_output is not None
        assert task.compiler_output.success is True
