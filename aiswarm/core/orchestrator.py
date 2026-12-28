from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

from aiswarm.utils.compat_log import get_logger
from aiswarm.schemas.task import Task, TaskState
from aiswarm.schemas.events import Event, EventType
from aiswarm.core.event_bus import EventBus
from aiswarm.core.deadlock_detector import DeadlockDetector
from aiswarm.core.checkpoint import CheckpointManager, save_task, load_task, list_checkpoints
from aiswarm.security.governor import EngineeringGovernor

logger = get_logger(__name__)


class Orchestrator:
    """
    Zymis Single-Lane Control Plane.

    Orchestrates direct task execution on the workspace with zero committee overhead.
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        event_bus: EventBus | None = None,
        governor: EngineeringGovernor | None = None,
    ) -> None:
        self._config = config or {}
        self._bus = event_bus or EventBus()
        self.governor = governor
        self._tasks: dict[str, Task] = {}
        self._agents: dict[str, Any] = {}
        self._semaphore = asyncio.Semaphore(self._config.get("max_concurrent_tasks", 10))
        self._deadlock_detector = DeadlockDetector(
            deadlock_timeout=self._config.get("deadlock_timeout", 300.0),
            scan_interval=self._config.get("scan_interval", 30.0),
        )
        self._checkpoint_mgr = CheckpointManager(
            interval=self._config.get("checkpoint_interval", 60.0)
        )
        self._running = False
        self._background_tasks: list[asyncio.Task] = []  # type: ignore[type-arg]
        self._task_store: Any | None = None

        self._deadlock_detector.on_deadlock(self._on_deadlock)

    def set_task_store(self, store: Any) -> None:
        """Attach a shared TaskStore to the orchestrator."""
        self._task_store = store
        logger.info("orchestrator.task_store_set", store_type=type(store).__name__)

    def register_agent(self, role: str, agent: Any) -> None:
        self._agents[role] = agent
        logger.info("orchestrator.agent_registered", role=role, agent=type(agent).__name__)

    def get_agent(self, role: str) -> Any | None:
        return self._agents.get(role)

    async def start(self) -> None:
        """Start the orchestrator and background services."""
        self._running = True
        logger.info("orchestrator.starting")

        await self._restore_checkpoints()

        self._background_tasks = [
            asyncio.create_task(
                self._deadlock_detector.run_forever(self._get_active_tasks),
                name="deadlock_detector",
            ),
            asyncio.create_task(
                self._checkpoint_mgr.run_forever(self._get_active_tasks),
                name="checkpoint_manager",
            ),
        ]

        await self._bus.publish(
            Event(
                event_type=EventType.SYSTEM_STARTED,
                source="orchestrator",
                payload={"active_tasks": len(self._tasks)},
            )
        )
        logger.info("orchestrator.started", agent_count=len(self._agents))

    async def shutdown(self) -> None:
        """Graceful shutdown — checkpoint all tasks, cancel background services."""
        logger.info("orchestrator.shutting_down")
        self._running = False
        self._deadlock_detector.stop()
        self._checkpoint_mgr.stop()

        for t in self._background_tasks:
            t.cancel()
        await asyncio.gather(*self._background_tasks, return_exceptions=True)

        for task in self._tasks.values():
            save_task(task)

        await self._bus.publish(
            Event(
                event_type=EventType.SYSTEM_SHUTDOWN,
                source="orchestrator",
                payload={"tasks_saved": len(self._tasks)},
            )
        )
        logger.info("orchestrator.shutdown_complete")

    async def submit_task(self, task: Task) -> Task:
        """Submit a task for direct single-lane execution."""
        if self.governor:
            self.governor.check_task_admission(
                {"task_id": task.task_id, "estimated_cost_usd": 0.01}
            )

        self._tasks[task.task_id] = task
        task.started_at = datetime.now(timezone.utc)
        self._deadlock_detector.notify_state_change(task)

        if self._task_store:
            if hasattr(self._task_store, "save"):
                await self._task_store.save(task)
            elif hasattr(self._task_store, "put"):
                await self._task_store.put(task)

        await self._bus.publish(
            Event(
                event_type=EventType.TASK_CREATED,
                source="orchestrator",
                task_id=task.task_id,
                payload={"title": task.title, "priority": task.priority.value},
            )
        )

        asyncio.create_task(self._execute(task), name=f"task:{task.task_id}")
        return task

    async def _execute(self, task: Task) -> None:
        """Run a task inside the concurrency semaphore via WorkflowEngine."""
        async with self._semaphore:
            from aiswarm.core.workflow_engine import WorkflowEngine

            engine = WorkflowEngine(self)
            try:
                await engine.run(task)
            except asyncio.CancelledError:
                logger.info("orchestrator.task_cancelled", task_id=task.task_id)
            except Exception as exc:  # noqa: BLE001
                logger.error("orchestrator.task_failed", task_id=task.task_id, error=str(exc))
            finally:
                self._deadlock_detector.notify_state_change(task)
                if self._task_store:
                    if hasattr(self._task_store, "save"):
                        await self._task_store.save(task)
                    elif hasattr(self._task_store, "put"):
                        await self._task_store.put(task)
                save_task(task)
                terminal_map = {
                    TaskState.MERGED: EventType.TASK_COMPLETED,
                    TaskState.REJECTED: EventType.TASK_REJECTED,
                    TaskState.DEADLOCK: EventType.TASK_DEADLOCK,
                    TaskState.CANCELLED: EventType.TASK_CANCELLED,
                }
                if task.state in terminal_map:
                    await self._bus.publish(
                        Event(
                            event_type=terminal_map[task.state],
                            source="orchestrator",
                            task_id=task.task_id,
                            payload={"state": task.state.value},
                        )
                    )

    async def cancel_task(self, task_id: str) -> bool:
        task = await self.get_task(task_id)
        if not task:
            return False
        from aiswarm.core.state_machine import StateMachine

        if StateMachine.can_transition(task.state, TaskState.CANCELLED):
            StateMachine.transition(
                task, TaskState.CANCELLED, "Cancelled by user", agent="orchestrator"
            )
            self._deadlock_detector.notify_state_change(task)
            if self._task_store:
                if hasattr(self._task_store, "save"):
                    await self._task_store.save(task)
                elif hasattr(self._task_store, "put"):
                    await self._task_store.put(task)
            save_task(task)
            return True
        return False

    async def get_task(self, task_id: str) -> Task | None:
        if task_id in self._tasks:
            return self._tasks[task_id]
        if self._task_store and hasattr(self._task_store, "get"):
            task = await self._task_store.get(task_id)
            if task is not None:
                self._tasks[task_id] = task
                return task
        task = load_task(task_id)
        if task is not None:
            self._tasks[task_id] = task
        return task

    async def list_tasks(self, state: TaskState | None = None) -> list[Task]:
        if self._task_store and hasattr(self._task_store, "get_all"):
            for t in await self._task_store.get_all():
                if t.task_id not in self._tasks:
                    self._tasks[t.task_id] = t
        tasks = list(self._tasks.values())
        if state:
            tasks = [t for t in tasks if t.state == state]
        return tasks

    def _get_active_tasks(self) -> list[Task]:
        return [t for t in self._tasks.values() if not t.is_terminal()]

    async def _on_deadlock(self, task: Task) -> None:
        logger.warning(
            "orchestrator.deadlock_detected", task_id=task.task_id, state=task.state.value
        )

    async def _restore_checkpoints(self) -> None:
        try:
            checkpoint_ids = list_checkpoints()
            for tid in checkpoint_ids:
                if tid not in self._tasks:
                    task = load_task(tid)
                    if task and not task.is_terminal():
                        self._tasks[tid] = task
                        logger.info("checkpoint.restored", task_id=tid)
        except Exception as exc:  # noqa: BLE001
            logger.warning("checkpoint.restore_failed", error=str(exc))

    @property
    def event_bus(self) -> EventBus:
        return self._bus

    @property
    def bus(self) -> EventBus:
        return self._bus

    @property
    def running(self) -> bool:
        return self._running
