"""Plan maintenance actions: reorder, list, delete, cleanup."""

from datetime import UTC, datetime

from . import registry
from .plan_model import _err, _get_current_plan, _ok


def _action_reorder(
    reason: str,
    execution_id: str,
    step_ids: list[str],
) -> str:
    """Reorder steps in the plan."""
    timestamp = datetime.now(UTC).isoformat()

    try:
        current_plan = _get_current_plan(execution_id)

        current_step_count = len(current_plan.steps)

        if len(step_ids) != current_step_count:
            return _err(
                tool="plan",
                reason=reason,
                message=(
                    "step_ids must contain each current step exactly "
                    "once. "
                    f"Expected {current_step_count} IDs, got "
                    f"{len(step_ids)}."
                ),
                metadata={
                    "timestamp": timestamp,
                    "action": "reorder",
                    "params": {"step_ids": step_ids},
                    "success": False,
                },
            )

        if len(set(step_ids)) != len(step_ids):
            return _err(
                tool="plan",
                reason=reason,
                message="step_ids contains duplicate step IDs.",
                metadata={
                    "timestamp": timestamp,
                    "action": "reorder",
                    "params": {"step_ids": step_ids},
                    "success": False,
                },
            )

        current_ids = {s.id for s in current_plan.steps}
        requested_ids = set(step_ids)

        if current_ids != requested_ids:
            missing = current_ids - requested_ids
            extra = requested_ids - current_ids
            error_parts = []
            if missing:
                error_parts.append(f"Missing steps: {missing}")
            if extra:
                error_parts.append(f"Unknown steps: {extra}")
            return _err(
                tool="plan",
                reason=reason,
                message="; ".join(error_parts),
                metadata={
                    "timestamp": timestamp,
                    "action": "reorder",
                    "params": {"step_ids": step_ids},
                    "success": False,
                },
            )

        db = registry.get_db()
        reordered_data = db.reorder_steps(execution_id, step_ids)

        if reordered_data is None:
            return _err(
                tool="plan",
                reason=reason,
                message="Failed to reorder steps.",
                metadata={
                    "timestamp": timestamp,
                    "action": "reorder",
                    "params": {"step_ids": step_ids},
                    "success": False,
                },
            )

        return _ok(
            tool="plan",
            reason=reason,
            result={
                "reordered_steps": reordered_data,
                "total_steps": len(reordered_data),
            },
            metadata={
                "timestamp": timestamp,
                "action": "reorder",
                "params": {"step_ids": step_ids},
                "execution_id": execution_id,
                "success": True,
            },
        )
    except Exception as exc:
        return _err(
            tool="plan",
            reason=reason,
            message=str(exc),
            metadata={
                "timestamp": timestamp,
                "action": "reorder",
                "params": {"step_ids": step_ids},
                "success": False,
            },
        )


def _action_list(reason: str, agent_id: str) -> str:
    """List all active plans for an agent."""
    timestamp = datetime.now(UTC).isoformat()

    try:
        db = registry.get_db()
        plans = db.list_plans(agent_id)
        return _ok(
            tool="plan",
            reason=reason,
            result={"plans": plans, "total": len(plans)},
            metadata={
                "timestamp": timestamp,
                "action": "list",
                "agent_id": agent_id,
            },
        )
    except Exception as exc:
        return _err(
            tool="plan",
            reason=reason,
            message=str(exc),
            metadata={
                "timestamp": timestamp,
                "action": "list",
                "success": False,
            },
        )


def _action_delete(reason: str, execution_id: str) -> str:
    """Soft-delete a plan."""
    timestamp = datetime.now(UTC).isoformat()

    try:
        db = registry.get_db()
        success = db.delete_plan(execution_id)

        if not success:
            return _err(
                tool="plan",
                reason=reason,
                message=f"Plan '{execution_id}' not found.",
                metadata={
                    "timestamp": timestamp,
                    "action": "delete",
                    "execution_id": execution_id,
                    "success": False,
                },
            )

        return _ok(
            tool="plan",
            reason=reason,
            result={
                "plan_id": execution_id,
                "message": "Plan deleted successfully",
            },
            metadata={
                "timestamp": timestamp,
                "action": "delete",
                "execution_id": execution_id,
                "success": True,
            },
        )
    except Exception as exc:
        return _err(
            tool="plan",
            reason=reason,
            message=str(exc),
            metadata={
                "timestamp": timestamp,
                "action": "delete",
                "success": False,
            },
        )


def _action_cleanup(reason: str, agent_id: str) -> str:
    """Clean up old inactive plans."""
    timestamp = datetime.now(UTC).isoformat()

    try:
        db = registry.get_db()
        count = db.cleanup_old_plans(agent_id=agent_id)
        return _ok(
            tool="plan",
            reason=reason,
            result={
                "cleaned_up": count,
                "message": f"Cleaned up {count} old plans",
            },
            metadata={
                "timestamp": timestamp,
                "action": "cleanup",
                "agent_id": agent_id,
            },
        )
    except Exception as exc:
        return _err(
            tool="plan",
            reason=reason,
            message=str(exc),
            metadata={
                "timestamp": timestamp,
                "action": "cleanup",
                "success": False,
            },
        )
