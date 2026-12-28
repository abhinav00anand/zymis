"""Application startup with Single-Lane Execution."""

from __future__ import annotations

import os
from typing import Any

import structlog

from aiswarm.llm.provider_router import ProviderRouter
from aiswarm.core.orchestrator import Orchestrator
from aiswarm.core.lifecycle import LifecycleManager
from aiswarm.core.cost_guard import CostGuard
from aiswarm.core.rate_limiter import ProviderRateLimiter
from aiswarm.core.redis_task_store import RedisTaskStore
from aiswarm.telemetry.logging import configure_logging
from aiswarm.telemetry.notifications import NotificationRouter
from aiswarm.security.auth import APIKeyValidator

logger = structlog.get_logger(__name__)


def _try_build_redis() -> Any:
    """Attempt to connect to Redis. Returns None if Redis is unavailable."""
    url = os.getenv("REDIS_URL")
    if not url:
        return None
    import importlib

    try:
        redis_mod = importlib.import_module("redis.asyncio")
        client = redis_mod.from_url(url, decode_responses=False)
        logger.info("startup.redis_configured", url=url)
        return client
    except Exception as exc:  # noqa: BLE001
        logger.warning("startup.redis_unavailable", error=str(exc))
        return None


def build_orchestrator(
    config: dict[str, Any] | None = None,
    repo_root: str = ".",
    api_key: str | None = None,
) -> tuple[Orchestrator, LifecycleManager]:
    """
    Wire up the Zymis Single-Lane stack and return the Orchestrator + LifecycleManager.
    """
    APIKeyValidator.verify_api_keys(api_key)

    cfg = config or {}
    agents_cfg = cfg.get("agents", {})

    configure_logging(
        level=os.getenv("LOG_LEVEL", "INFO"),
        log_format=os.getenv("LOG_FORMAT", "console"),
    )

    redis_client = _try_build_redis()

    from aiswarm.security.governor import EngineeringGovernor

    governor = EngineeringGovernor(
        max_daily_budget_usd=float(os.getenv("MAX_DAILY_SPEND_USD", "100.0")),
        max_session_budget_usd=float(os.getenv("MAX_SESSION_SPEND_USD", "10.0")),
    )
    cost_guard = CostGuard(
        max_daily_usd=float(os.getenv("MAX_DAILY_SPEND_USD", "100.0")),
        max_session_usd=float(os.getenv("MAX_SESSION_SPEND_USD", "10.0")),
        redis_client=redis_client,
        governor=governor,
    )
    rate_limiter = ProviderRateLimiter()
    task_store = RedisTaskStore(redis_client=redis_client)

    router = ProviderRouter(
        cost_guard=cost_guard,
        rate_limiter=rate_limiter,
    )
    logger.info(
        "startup.providers_available",
        providers=router.list_available(),
    )

    from aiswarm.agents.coder.agent import CoderAgent
    from aiswarm.agents.precheck.agent import PreCheckAgent
    from aiswarm.compiler.build_system import BuildSystem
    from aiswarm.compiler.python import PythonCompiler
    from aiswarm.testing.unit_runner import UnitRunner
    from aiswarm.core.merge_controller import MergeController

    is_notebook = os.getenv("ZYMIS_NOTEBOOK_MODE") in ("1", "true", "True")
    if is_notebook:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")

    from aiswarm.llm.provider_router import get_adapter_model

    adapter_model = get_adapter_model() if is_notebook else "qwen/qwen3.8-27b"
    default_prefs = (
        [
            "adapter",
            "groq",
            "novita",
            "viento",
            "openai",
            "anthropic",
            "gemini",
            "deepseek",
            "local",
        ]
        if is_notebook
        else ["groq", "novita", "viento", "openai", "anthropic", "gemini", "deepseek", "local"]
    )

    def _model(role: str, default: str) -> str:
        return agents_cfg.get(role, {}).get("model", adapter_model if is_notebook else default)

    def _pref(role: str) -> list[str]:
        return agents_cfg.get(role, {}).get("provider_preference", default_prefs)

    coder = CoderAgent(
        router=router,
        model=_model("coder", "qwen/qwen3.8-27b"),
        provider_preference=_pref("coder"),
        temperature=0.15,
        max_tokens=8192,
    )
    precheck = PreCheckAgent(
        router=router,
        model=_model("precheck", "qwen/qwen3.8-27b"),
        provider_preference=_pref("precheck"),
        temperature=0.0,
        max_tokens=1024,
    )

    build_system = BuildSystem()
    PythonCompiler(timeout=30.0)
    unit_runner = UnitRunner(repo_root=repo_root, timeout=120.0)

    class _CompilerAgent:
        role = "compiler"

        async def run(self, task: Any) -> None:
            await build_system.compile(task)

    class _TesterAgent:
        role = "tester"

        async def run(self, task: Any) -> None:
            await unit_runner.run(task)

    orchestrator = Orchestrator(
        config=cfg.get("orchestrator", {}),
        governor=governor,
    )

    if hasattr(orchestrator, "set_task_store"):
        orchestrator.set_task_store(task_store)

    merge_controller = MergeController(repo_root=repo_root)

    orchestrator.register_agent("coder", coder)
    orchestrator.register_agent("boss", coder)
    orchestrator.register_agent("precheck", precheck)
    orchestrator.register_agent("compiler", _CompilerAgent())
    orchestrator.register_agent("tester", _TesterAgent())
    orchestrator.register_agent("merge_controller", merge_controller)

    notifications = NotificationRouter()
    lifecycle = LifecycleManager()
    lifecycle.register("notifications", notifications, priority=90)
    lifecycle.register("orchestrator", orchestrator, priority=100)

    return orchestrator, lifecycle
