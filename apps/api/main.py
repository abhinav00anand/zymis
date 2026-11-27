"""
Zymis FastAPI Application.

Endpoints:
  POST /tasks                   — submit a new task
  GET  /tasks                   — list all tasks
  GET  /tasks/{id}              — get task detail
  POST /tasks/{id}/cancel       — cancel a running task
  POST /tasks/{id}/force-merge  — operator force-merge (bypass all gates)
  POST /tasks/{id}/retry        — reset and re-queue a failed task
  GET  /health                  — liveness check
  GET  /metrics/summary         — system-wide metrics summary
  GET  /cost/status             — budget and cost circuit breaker status
  GET  /providers               — list available LLM providers with health
  GET  /rag/status              — RAG index status
"""

from __future__ import annotations

import os
import secrets
import sys
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

# Guard against broken C-extension wheels (e.g. ujson DLL load failure on Windows/Python 3.14+)
if "ujson" not in sys.modules:
    try:
        import ujson  # noqa: F401
    except ImportError:
        sys.modules["ujson"] = None  # type: ignore[assignment]

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel

from aiswarm.schemas.task import Task, TaskState, TaskPriority, TaskClass
from aiswarm.bootstrap.startup import build_orchestrator
from aiswarm.telemetry.logging import configure_logging

# ── Application state ─────────────────────────────────────────────────────────
_orchestrator = None
_lifecycle = None
_router_ref = None  # holds the ProviderRouter for cost/rate stats


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global _orchestrator, _lifecycle, _router_ref
    import time

    app.state.start_time = time.time()

    from aiswarm.security.auth import APIKeyValidator

    APIKeyValidator.verify_api_keys()

    configure_logging()
    _orchestrator, _lifecycle = build_orchestrator(repo_root=".")
    # Expose the ProviderRouter for /cost/status
    try:
        boss = _orchestrator._agents.get("boss")
        if boss and hasattr(boss, "_router"):
            _router_ref = boss._router
    except Exception:  # noqa: BLE001
        pass
    await _lifecycle.startup()
    yield
    await _lifecycle.shutdown()


app = FastAPI(
    title="Zymis API",
    description="Lightweight multi-agent orchestration framework",
    version="0.1.4",
    lifespan=lifespan,
)

# ── CORS Configuration (Strict origin allowlist) ─────────────────────────────
_DEFAULT_CORS_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5000",
    "http://127.0.0.1:5000",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]


def resolve_cors_configuration() -> tuple[list[str], bool]:
    """
    Resolve CORS allowed origins and credentials policy.
    Disallows wildcard origins when credentials are enabled.
    """
    cors_env = os.getenv("ZYMIS_CORS_ORIGINS", "").strip()
    if cors_env:
        origins = [o.strip() for o in cors_env.split(",") if o.strip()]
        if not origins:
            origins = list(_DEFAULT_CORS_ORIGINS)
    else:
        origins = list(_DEFAULT_CORS_ORIGINS)

    if "*" in origins:
        # Security hardening: credentials MUST be disabled when wildcard is present
        return ["*"], False
    return origins, True


allowed_origins, allow_credentials = resolve_cors_configuration()

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=allow_credentials,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "Accept"],
)


# ── Authentication Dependency ─────────────────────────────────────────────────
security_scheme = HTTPBearer(auto_error=False)


def verify_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(security_scheme),
) -> str:
    """
    Enforce strict Bearer token authentication against configured ZYMIS_API_KEY.
    No fallback to cloud LLM provider keys and no insecure local/dev bypasses.
    Returns HTTP 401 Unauthorized for missing, whitespace, or invalid tokens,
    or when ZYMIS_API_KEY is not configured on the server.
    """
    expected_key = os.getenv("ZYMIS_API_KEY", "").strip()
    if not expected_key:
        raise HTTPException(
            status_code=401,
            detail="Server security error: ZYMIS_API_KEY is not configured on server.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not credentials or not credentials.credentials or not credentials.credentials.strip():
        raise HTTPException(
            status_code=401,
            detail="Missing Bearer authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = credentials.credentials.strip()
    if not secrets.compare_digest(token, expected_key):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: Invalid or expired API token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return token


# ── Request / response models ─────────────────────────────────────────────────


class CreateTaskRequest(BaseModel):
    title: str
    description: str
    target_files: list[str] = []
    target_language: str = "python"
    task_class: str = "FEATURE"
    priority: str = "NORMAL"
    acceptance_criteria: list[str] = []
    max_retries: int = 5


class TaskSummary(BaseModel):
    task_id: str
    title: str
    state: str
    priority: str
    retry_count: int
    merged: bool
    total_tokens_used: int
    estimated_cost_usd: float


class ForceMergeRequest(BaseModel):
    reason: str


# ── Dependency ────────────────────────────────────────────────────────────────


def get_orchestrator():  # type: ignore[return]
    if _orchestrator is None:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized")
    return _orchestrator


# ── Routes ────────────────────────────────────────────────────────────────────


@app.get("/health", tags=["system"])
async def health() -> dict[str, Any]:
    from aiswarm.security.auth import APIKeyValidator
    import time

    keys = APIKeyValidator.get_configured_keys()
    masked_keys = {k: "***" for k in keys}
    uptime = time.time() - getattr(app.state, "start_time", time.time())

    return {
        "status": "healthy",
        "version": "1.0.0",
        "orchestrator": _orchestrator.summary() if _orchestrator else None,
        "configured_keys": masked_keys,
        "uptime": uptime,
    }


@app.get("/audit", tags=["security"], dependencies=[Depends(verify_token)])
async def get_audit_log(_token: str = Depends(verify_token)) -> list[dict[str, Any]]:
    from aiswarm.security.audit import get_audit_ledger

    ledger = get_audit_ledger()
    events = await ledger.get_events(limit=100)
    return [
        e.model_dump(mode="json") if hasattr(e, "model_dump") else getattr(e, "__dict__", str(e))
        for e in events
    ]


@app.post(
    "/tasks", response_model=TaskSummary, tags=["tasks"], dependencies=[Depends(verify_token)]
)
async def create_task(
    req: CreateTaskRequest,
    orc: Any = Depends(get_orchestrator),
    _token: str = Depends(verify_token),
) -> TaskSummary:
    task = Task(
        title=req.title,
        description=req.description,
        target_files=req.target_files,
        target_language=req.target_language,
        task_class=TaskClass(req.task_class),
        priority=TaskPriority(req.priority),
        acceptance_criteria=req.acceptance_criteria,
        max_retries=req.max_retries,
    )
    submitted = await orc.submit_task(task)
    return _to_summary(submitted)


@app.get(
    "/tasks", response_model=list[TaskSummary], tags=["tasks"], dependencies=[Depends(verify_token)]
)
async def list_tasks(
    state: str | None = None,
    orc: Any = Depends(get_orchestrator),
    _token: str = Depends(verify_token),
) -> list[TaskSummary]:
    state_filter = TaskState(state) if state else None
    tasks = await orc.list_tasks(state=state_filter)
    return [_to_summary(t) for t in tasks]


@app.get(
    "/tasks/{task_id}",
    response_model=dict[str, Any],
    tags=["tasks"],
    dependencies=[Depends(verify_token)],
)
async def get_task(
    task_id: str,
    orc: Any = Depends(get_orchestrator),
    _token: str = Depends(verify_token),
) -> dict[str, Any]:
    task = await orc.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    return task.model_dump(mode="json")


@app.post("/tasks/{task_id}/cancel", tags=["tasks"], dependencies=[Depends(verify_token)])
async def cancel_task(
    task_id: str,
    orc: Any = Depends(get_orchestrator),
    _token: str = Depends(verify_token),
) -> dict[str, str]:
    cancelled = await orc.cancel_task(task_id)
    if not cancelled:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    return {"status": "cancelled", "task_id": task_id}


@app.post("/tasks/{task_id}/force-merge", tags=["tasks"], dependencies=[Depends(verify_token)])
async def force_merge_task(
    task_id: str,
    req: ForceMergeRequest,
    orc: Any = Depends(get_orchestrator),
    _token: str = Depends(verify_token),
) -> dict[str, Any]:
    """
    Operator override — merge a task bypassing all critic and test gates.
    Requires a mandatory reason for the audit log.
    """
    task = await orc.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")

    if task.state == TaskState.MERGED:
        return {"status": "already_merged", "task_id": task_id}

    from aiswarm.core.force_merge import ForceMergeOperator

    op = ForceMergeOperator()
    try:
        await op.force_merge(task, reason=req.reason, operator="api")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"status": "force_merged", "task_id": task_id, "reason": req.reason}


@app.post("/tasks/{task_id}/retry", tags=["tasks"], dependencies=[Depends(verify_token)])
async def retry_task(
    task_id: str,
    orc: Any = Depends(get_orchestrator),
    _token: str = Depends(verify_token),
) -> dict[str, Any]:
    """Reset retry counter and re-queue a failed/deadlocked task."""
    task = await orc.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")

    if task.state == TaskState.MERGED:
        raise HTTPException(status_code=400, detail="Cannot retry a merged task")

    task.retry_count = 0
    task.state = TaskState.NEW
    submitted = await orc.submit_task(task)
    return {"status": "requeued", "task_id": task_id, "state": submitted.state.value}


@app.get("/metrics/summary", tags=["metrics"], dependencies=[Depends(verify_token)])
async def metrics_summary(
    orc: Any = Depends(get_orchestrator),
    _token: str = Depends(verify_token),
) -> dict[str, Any]:
    return orc.summary()


@app.get("/cost/status", tags=["metrics"], dependencies=[Depends(verify_token)])
async def cost_status(_token: str = Depends(verify_token)) -> dict[str, Any]:
    """Return current budget consumption and remaining allowances."""
    if _router_ref is not None:
        guard = _router_ref.cost_guard
        return guard.check_budget_remaining()
    # Fallback: zero budget consumed (no LLM calls made yet)
    return {
        "session_cost_usd": 0.0,
        "session_tokens": 0,
        "session_limit_usd": float(os.getenv("MAX_SESSION_SPEND_USD", "10.0")),
        "daily_limit_usd": float(os.getenv("MAX_DAILY_SPEND_USD", "100.0")),
        "session_remaining_usd": float(os.getenv("MAX_SESSION_SPEND_USD", "10.0")),
        "provider_breakdown": {},
    }


@app.get("/providers", tags=["system"], dependencies=[Depends(verify_token)])
async def list_providers(_token: str = Depends(verify_token)) -> dict[str, Any]:
    from aiswarm.llm.provider_router import ProviderRouter

    router = _router_ref or ProviderRouter()
    return {
        "available": router.list_available(),
        "stats": router.stats,
    }


@app.get("/rag/status", tags=["system"], dependencies=[Depends(verify_token)])
async def rag_status(_token: str = Depends(verify_token)) -> dict[str, Any]:
    """Return RAG index health and document count."""
    try:
        from aiswarm.rag.retriever import RAGRetriever

        retriever = RAGRetriever()
        return retriever.status()
    except Exception as exc:  # noqa: BLE001
        return {"status": "unavailable", "error": str(exc)}


class DirectModelRequest(BaseModel):
    prompt: str
    model: str = "gpt-4o"
    system_prompt: str = "You are a helpful AI assistant coordinated by Zymis."
    temperature: float = 0.7


@app.post("/direct-model/run", tags=["direct-model"], dependencies=[Depends(verify_token)])
async def run_direct_model(
    req: DirectModelRequest,
    _token: str = Depends(verify_token),
) -> dict[str, Any]:
    """Execute a direct LLM model prompt coordinated with Zymis security and audit logging."""
    from aiswarm.llm.direct_runner import DirectModelCoordinator
    from aiswarm.llm.provider_router import ProviderRouter

    router = _router_ref or ProviderRouter()
    coord = DirectModelCoordinator(llm_adapter=router)
    return await coord.run_direct(
        prompt=req.prompt,
        model=req.model,
        system_prompt=req.system_prompt,
        temperature=req.temperature,
    )


def _to_summary(task: Task) -> TaskSummary:
    return TaskSummary(
        task_id=task.task_id,
        title=task.title,
        state=task.state.value,
        priority=task.priority.value,
        retry_count=task.retry_count,
        merged=task.merged,
        total_tokens_used=task.total_tokens_used,
        estimated_cost_usd=task.estimated_cost_usd,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "apps.api.main:app",
        host="127.0.0.1",
        port=int(os.getenv("PORT", "5000")),
        reload=False,
        log_level="info",
    )
