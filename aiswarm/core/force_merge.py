"""Force."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import structlog

from aiswarm.schemas.task import Task, TaskState

logger = structlog.get_logger(__name__)


class ForceMergeOperator:
    """
    Operator-level override that bypasses the normal 5-gate merge controller.

    Usage::

        op = ForceMergeOperator()
        await op.force_merge(task, reason="Performance critic wrong about FFT algorithm")
    """

    def __init__(self, repo_root: str = ".", merge_controller: Any | None = None) -> None:
        self._repo_root = repo_root
        self._merge_controller = merge_controller

    async def force_merge(
        self,
        task: Task,
        reason: str,
        operator: str = "unknown",
    ) -> None:
        """
        Force a task into MERGED state, bypassing all gates.

        Args:
            task: The Task to force-merge.
            reason: Mandatory explanation for why gates are being bypassed.
            operator: Identity of the operator (for audit trail).

        Raises:
            ValueError: If reason is empty (reason is mandatory).
            RuntimeError: If file writing fails.
        """
        if not reason or len(reason.strip()) < 10:
            raise ValueError(
                "Force-merge requires a non-empty reason (at least 10 characters). "
                "Document explicitly why quality gates are being bypassed."
            )

        if task.state == TaskState.MERGED:
            logger.warning(
                "force_merge.already_merged",
                task_id=task.task_id,
            )
            return

        # Write files to disk if code or files exist BEFORE transitioning state
        has_code = bool(task.generated_code and task.generated_code.strip())
        has_files = bool(
            getattr(task, "generated_files", None)
            or (
                hasattr(task, "metadata") and task.metadata and task.metadata.get("generated_files")
            )
        )
        written: list[Path] = []
        if (task.target_files or has_files) and (has_code or has_files):
            from aiswarm.core.merge_controller import MergeController

            mc = self._merge_controller or MergeController(repo_root=self._repo_root)
            try:
                written = await mc._write_files(task)
            except Exception as exc:
                logger.error("force_merge.write_files_failed", task_id=task.task_id, error=str(exc))
                raise RuntimeError(
                    f"Force-merge aborted: failed to write files to disk: {exc}"
                ) from exc

        # Record to immutable audit ledger
        try:
            from aiswarm.security.audit import get_audit_ledger

            get_audit_ledger().record_event(
                event_type="FORCE_MERGE_EXECUTED",
                agent=f"operator:{operator}",
                details={
                    "task_id": task.task_id,
                    "operator": operator,
                    "reason": reason,
                    "previous_state": task.state.value,
                    "files_written": [str(p) for p in written],
                },
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("force_merge.audit_ledger_failed", error=str(exc))

        task.boss_override = f"[FORCE-MERGE by {operator}] {reason}"
        task.merged = True
        task.merged_at = datetime.now(timezone.utc)
        task.merged_by = f"force_merge:{operator}"
        task.completed_at = datetime.now(timezone.utc)
        task.metadata["force_merged"] = True
        task.metadata["force_merge_reason"] = reason
        task.metadata["force_merge_operator"] = operator
        task.metadata["force_merge_at"] = datetime.now(timezone.utc).isoformat()
        if written:
            task.metadata["files_written"] = [str(p) for p in written]

        # Force-merge bypasses the FSM transition graph — this is intentional.
        # It is a break-glass mechanism that must work from ANY state.
        # We directly call task.transition() which records the audit trail
        # without going through StateMachine.can_transition() validation.
        task.transition(
            TaskState.MERGED,
            reason=f"[FORCE-MERGE] {reason}",
            agent=f"force_merge_operator:{operator}",
            evidence={
                "bypassed_gates": True,
                "operator": operator,
                "reason": reason,
                "files_written": [str(p) for p in written],
            },
        )

        # Emit a high-severity warning so this always appears in logs
        logger.warning(
            "force_merge.executed",
            task_id=task.task_id,
            operator=operator,
            reason=reason,
            state_before=task.state_history[-2].from_state.value
            if len(task.state_history) >= 2
            else "unknown",
        )
