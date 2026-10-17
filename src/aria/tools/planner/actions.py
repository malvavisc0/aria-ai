"""Plan and step mutation actions."""

import uuid
from datetime import UTC, datetime

from . import registry
from .plan_model import (
    Plan,
    PlanStep,
    StepStatus,
    _err,
    _get_current_plan,
    _ok,
    _serialize_plan,
    _serialize_step,
)


def _action_create(
    reason: str,
    task: str,
    steps: list[str],
    agent_id: str,
) -> str:
    """Create a new execution plan with the given task and steps."""
    timestamp = datetime.now(UTC).isoformat()

    try:
        # Create plan steps
        plan_steps = [
            PlanStep(
                id=uuid.uuid4().hex[:8],
                description=step_desc,
                status=StepStatus.PENDING,
            )
            for step_desc in steps
        ]

        plan = Plan(task=task, steps=plan_steps, agent_id=agent_id)
        execution_id = plan.id
        created_at = plan.created_at

        db = registry.get_db()
        db.save_plan(
            plan_id=execution_id,
            agent_id=agent_id,
            task=task,
            steps=[_serialize_step(s) for s in plan.steps],
            created_at=created_at,
        )

        return _ok(
            tool="plan",
            reason=reason,
            result=_serialize_plan(plan),
            metadata={
                "timestamp": timestamp,
                "action": "create",
                "params": {
                    "task": task,
                    "steps": steps,
                    "agent_id": agent_id,
                },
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
                "action": "create",
                "params": {"task": task, "steps": steps},
                "success": False,
            },
        )


def _action_get(reason: str, execution_id: str) -> str:
    """Get the current plan status."""
    timestamp = datetime.now(UTC).isoformat()

    try:
        current_plan = _get_current_plan(execution_id)
        return _ok(
            tool="plan",
            reason=reason,
            result=_serialize_plan(current_plan),
            metadata={
                "timestamp": timestamp,
                "action": "get",
                "execution_id": execution_id,
            },
        )
    except Exception as exc:
        return _err(
            tool="plan",
            reason=reason,
            message=str(exc),
            metadata={
                "timestamp": timestamp,
                "action": "get",
                "execution_id": execution_id,
            },
        )


def _action_update(
    reason: str,
    execution_id: str,
    step_id: str,
    status: str | None,
    result: str | None,
) -> str:
    """Update a step's status and optionally its result."""
    timestamp = datetime.now(UTC).isoformat()

    try:
        # Validate status
        if status is None:
            return _err(
                tool="plan",
                reason=reason,
                message="status is required for update action",
                metadata={
                    "timestamp": timestamp,
                    "action": "update",
                    "params": {"step_id": step_id},
                    "success": False,
                },
            )

        try:
            new_status = StepStatus(status.lower())
        except ValueError:
            valid_statuses = [s.value for s in StepStatus]
            return _err(
                tool="plan",
                reason=reason,
                message=(f"Invalid status '{status}'. Valid values: {valid_statuses}"),
                metadata={
                    "timestamp": timestamp,
                    "action": "update",
                    "params": {"step_id": step_id, "status": status},
                    "success": False,
                },
            )

        db = registry.get_db()
        success = db.update_step(execution_id, step_id, new_status.value, result)

        if not success:
            return _err(
                tool="plan",
                reason=reason,
                message=f"Step '{step_id}' not found in plan.",
                metadata={
                    "timestamp": timestamp,
                    "action": "update",
                    "params": {"step_id": step_id, "status": status},
                    "success": False,
                },
            )

        current_plan = _get_current_plan(execution_id)
        step = next((s for s in current_plan.steps if s.id == step_id), None)

        if step is None:
            return _err(
                tool="plan",
                reason=reason,
                message=f"Step '{step_id}' not found in plan.",
                metadata={
                    "timestamp": timestamp,
                    "action": "update",
                    "params": {"step_id": step_id, "status": status},
                    "success": False,
                },
            )

        return _ok(
            tool="plan",
            reason=reason,
            result=_serialize_step(step),
            metadata={
                "timestamp": timestamp,
                "action": "update",
                "params": {
                    "step_id": step_id,
                    "status": status,
                    "result": result,
                },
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
                "action": "update",
                "params": {"step_id": step_id, "status": status},
                "success": False,
            },
        )


def _action_add(
    reason: str,
    execution_id: str,
    after_step_id: str | None,
    description: str,
) -> str:
    """Add a new step after a specified step or at the end."""
    timestamp = datetime.now(UTC).isoformat()

    try:
        step_id = str(uuid.uuid4())

        db = registry.get_db()
        step_data = db.add_step(execution_id, step_id, description, after_step_id)

        if step_data is None:
            return _err(
                tool="plan",
                reason=reason,
                message=f"Step '{after_step_id}' not found in plan.",
                metadata={
                    "timestamp": timestamp,
                    "action": "add",
                    "params": {
                        "after_step_id": after_step_id,
                        "description": description,
                    },
                    "success": False,
                },
            )

        step_data["status"] = StepStatus(step_data["status"])
        step = PlanStep(**step_data)

        current_plan = _get_current_plan(execution_id)

        return _ok(
            tool="plan",
            reason=reason,
            result={
                **_serialize_step(step),
                "inserted_after": after_step_id,
                "total_steps": len(current_plan.steps),
            },
            metadata={
                "timestamp": timestamp,
                "action": "add",
                "params": {
                    "after_step_id": after_step_id,
                    "description": description,
                },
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
                "action": "add",
                "params": {
                    "after_step_id": after_step_id,
                    "description": description,
                },
                "success": False,
            },
        )


def _action_remove(
    reason: str,
    execution_id: str,
    step_id: str,
) -> str:
    """Remove a step from the plan."""
    timestamp = datetime.now(UTC).isoformat()

    try:
        db = registry.get_db()
        removed_data = db.remove_step(execution_id, step_id)

        if removed_data is None:
            return _err(
                tool="plan",
                reason=reason,
                message=f"Step '{step_id}' not found in plan.",
                metadata={
                    "timestamp": timestamp,
                    "action": "remove",
                    "params": {"step_id": step_id},
                    "success": False,
                },
            )

        current_plan = _get_current_plan(execution_id)

        return _ok(
            tool="plan",
            reason=reason,
            result={
                "removed_step_id": removed_data["id"],
                "description": removed_data["description"],
                "remaining_steps": len(current_plan.steps),
            },
            metadata={
                "timestamp": timestamp,
                "action": "remove",
                "params": {"step_id": step_id},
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
                "action": "remove",
                "params": {"step_id": step_id},
                "success": False,
            },
        )


def _action_replace(
    reason: str,
    execution_id: str,
    step_id: str,
    description: str,
) -> str:
    """Replace a step's description."""
    timestamp = datetime.now(UTC).isoformat()

    try:
        current_plan = _get_current_plan(execution_id)
        old_description = None
        for s in current_plan.steps:
            if s.id == step_id:
                old_description = s.description
                break

        if old_description is None:
            return _err(
                tool="plan",
                reason=reason,
                message=f"Step '{step_id}' not found in plan.",
                metadata={
                    "timestamp": timestamp,
                    "action": "replace",
                    "params": {"step_id": step_id, "description": description},
                    "success": False,
                },
            )

        db = registry.get_db()
        success = db.update_step(execution_id, step_id, description=description)

        if not success:
            return _err(
                tool="plan",
                reason=reason,
                message=f"Step '{step_id}' not found in plan.",
                metadata={
                    "timestamp": timestamp,
                    "action": "replace",
                    "params": {"step_id": step_id, "description": description},
                    "success": False,
                },
            )

        current_plan = _get_current_plan(execution_id)
        step = next((s for s in current_plan.steps if s.id == step_id), None)

        if step is None:
            return _err(
                tool="plan",
                reason=reason,
                message=f"Step '{step_id}' not found in plan.",
                metadata={
                    "timestamp": timestamp,
                    "action": "replace",
                    "params": {"step_id": step_id, "description": description},
                    "success": False,
                },
            )

        return _ok(
            tool="plan",
            reason=reason,
            result={
                **_serialize_step(step),
                "old_description": old_description,
                "new_description": step.description,
            },
            metadata={
                "timestamp": timestamp,
                "action": "replace",
                "params": {"step_id": step_id, "description": description},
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
                "action": "replace",
                "params": {"step_id": step_id, "description": description},
                "success": False,
            },
        )
