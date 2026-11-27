"""
Shared E2E Fixtures for Zymis 4-Tier Test Suite.
Provides isolated environments, test clients, spy retrievers, mock provider routers,
and filesystem sandboxes to ensure 100% offline, deterministic testing.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable, Generator

import pytest
from starlette.testclient import TestClient
from typer.testing import CliRunner

from aiswarm.schemas.task import (
    BenchmarkOutput,
    CompilerOutput,
    CriticReview,
    ReviewDecision,
    Task,
    TaskClass,
    TaskPriority,
    TaskState,
    TestOutput,
)
from aiswarm.utils.hashing import sha256_hex


# ── Environment & Checkpoint Isolation ─────────────────────────────────────────


@pytest.fixture
def isolated_env() -> Generator[dict[str, str], None, None]:
    """Isolate os.environ around tests and restore original state on exit."""
    old_env = os.environ.copy()
    yield os.environ
    os.environ.clear()
    os.environ.update(old_env)


@pytest.fixture
def isolated_gateway_env(isolated_env: dict[str, str]) -> Generator[str, None, None]:
    """
    Sets a known ZYMIS_API_KEY and clears external provider keys
    to test API gateway auth boundaries deterministically.
    """
    test_key = "test_zymis_api_key_secret_123"
    isolated_env["ZYMIS_API_KEY"] = test_key
    # Remove any ambient cloud provider keys
    for k in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GOOGLE_API_KEY",
        "DEEPSEEK_API_KEY",
        "VIENTO_API_KEY",
        "ZYMIS_ALLOW_ANONYMOUS",
        "ZYMIS_LOCAL_MODE",
        "ZYMIS_DEFERRED_INIT",
    ):
        isolated_env.pop(k, None)
    yield test_key


@pytest.fixture
def isolated_checkpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect aiswarm.core.checkpoint._CHECKPOINT_DIR to an isolated temp folder."""
    cp_dir = tmp_path / "checkpoints"
    cp_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("aiswarm.core.checkpoint._CHECKPOINT_DIR", cp_dir)
    return cp_dir


# ── Test Clients & CLI Runners ────────────────────────────────────────────────


@pytest.fixture
def gateway_client() -> TestClient:
    """Client for testing FastAPI gateway endpoints without starting background lifespan workers."""
    from apps.api.main import app

    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def cli_runner() -> CliRunner:
    """Runner for invoking Typer CLI commands in an isolated process context."""
    return CliRunner()


# ── RAG Spy Retriever & File Workspace ────────────────────────────────────────


class SpyRetriever:
    """Captures calls to index_file for verifying RAG indexing behavior."""

    def __init__(self) -> None:
        self.indexed_files: dict[str, str] = {}

    def index_file(self, path: str, content: str) -> None:
        self.indexed_files[path] = content

    def clear(self) -> None:
        self.indexed_files.clear()


@pytest.fixture
def spy_retriever() -> SpyRetriever:
    """Returns a fresh SpyRetriever instance."""
    return SpyRetriever()


@pytest.fixture
def repo_workspace(tmp_path: Path) -> Callable[[dict[str, str]], Path]:
    """
    Factory fixture providing a helper to populate a temporary directory tree
    with relative filepaths and text contents.
    """

    def _create(files: dict[str, str]) -> Path:
        for rel_path, content in files.items():
            dest = tmp_path / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
        return tmp_path

    return _create


# ── Task Schema Factories ─────────────────────────────────────────────────────


@pytest.fixture
def task_factory() -> Callable[..., Task]:
    """Factory fixture for constructing Task instances with sensible defaults."""

    def _create(
        title: str = "Test Task",
        description: str = "A test task for E2E validation",
        target_files: list[str] | None = None,
        target_language: str = "python",
        state: TaskState = TaskState.NEW,
        priority: TaskPriority = TaskPriority.NORMAL,
        task_class: TaskClass = TaskClass.FEATURE,
        generated_code: str | None = None,
        generated_files: dict[str, str] | None = None,
        reviews: list[CriticReview] | None = None,
        compiler_output: CompilerOutput | None = None,
        test_output: TestOutput | None = None,
        benchmark_output: BenchmarkOutput | None = None,
        metadata: dict[str, Any] | None = None,
        max_retries: int = 5,
    ) -> Task:
        task = Task(
            title=title,
            description=description,
            target_files=target_files or ["main.py"],
            target_language=target_language,
            state=state,
            priority=priority,
            task_class=task_class,
            metadata=metadata or {},
            max_retries=max_retries,
        )
        if generated_code is not None:
            task.generated_code = generated_code
            task.generated_code_hash = sha256_hex(generated_code)
        if generated_files is not None:
            task.generated_files = generated_files
        if reviews is not None:
            task.reviews = reviews
        if compiler_output is not None:
            task.compiler_output = compiler_output
        if test_output is not None:
            task.test_output = test_output
        if benchmark_output is not None:
            task.benchmark_output = benchmark_output
        return task

    return _create


# ── Deterministic Offline Provider Router ────────────────────────────────────


class OfflineMockLLM:
    """Deterministic offline mock adapter that responds without network calls."""

    def __init__(self, responses: dict[str, str] | None = None) -> None:
        self.responses = responses or {}
        self.call_history: list[dict[str, Any]] = []

    async def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> str:
        prompt = messages[-1].get("content", "") if messages else ""
        self.call_history.append({"prompt": prompt, "model": model, "temp": temperature})
        for key, resp in self.responses.items():
            if key in prompt:
                return resp
        return f"Mock response for model {model} (prompt length: {len(prompt)})"

    def is_available(self) -> bool:
        return True


@pytest.fixture
def mock_llm_provider() -> OfflineMockLLM:
    """Fixture providing an offline mock LLM provider."""
    return OfflineMockLLM()
