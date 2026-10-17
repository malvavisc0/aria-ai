"""Planner data model, serialization, and response helpers."""

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from aria.tools import tool_response

from . import registry


class StepStatus(StrEnum):
    """Status of a plan step."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class PlanStep:
    """A single step in an execution plan."""

    id: str
    description: str
    status: StepStatus = StepStatus.PENDING
    result: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


@dataclass
class Plan:
    """An execution plan containing ordered steps."""

    task: str
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    steps: list[PlanStep] = field(default_factory=list)
    agent_id: str = "default"
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


def _dict_to_plan(data: dict) -> Plan:
    """Convert database dict to Plan dataclass."""
    plan_steps = [
        PlanStep(
            id=step["id"],
            description=step["description"],
            status=StepStatus(step["status"]),
            result=step.get("result"),
            created_at=step["created_at"],
            updated_at=step["updated_at"],
        )
        for step in data["steps"]
    ]
    return Plan(
        id=data["plan_id"],
        agent_id=data.get("agent_id", "default"),
        task=data["task"],
        steps=plan_steps,
        created_at=data["created_at"],
        updated_at=data["updated_at"],
    )


def _serialize_step(step: PlanStep) -> dict[str, object]:
    """Serialize a plan step for tool responses."""
    return {
        "id": step.id,
        "description": step.description,
        "status": step.status.value,
        "result": step.result,
        "created_at": step.created_at,
        "updated_at": step.updated_at,
    }


def _serialize_plan(plan: Plan) -> dict[str, object]:
    """Serialize a plan for tool responses."""
    completed = sum(1 for s in plan.steps if s.status == StepStatus.COMPLETED)
    failed = sum(1 for s in plan.steps if s.status == StepStatus.FAILED)
    in_progress = sum(1 for s in plan.steps if s.status == StepStatus.IN_PROGRESS)
    pending = sum(1 for s in plan.steps if s.status == StepStatus.PENDING)

    return {
        "plan_id": plan.id,
        "agent_id": plan.agent_id,
        "task": plan.task,
        "steps": [_serialize_step(step) for step in plan.steps],
        "total_steps": len(plan.steps),
        "progress": {
            "total": len(plan.steps),
            "completed": completed,
            "failed": failed,
            "in_progress": in_progress,
            "pending": pending,
        },
        "created_at": plan.created_at,
        "updated_at": plan.updated_at,
    }


def _get_current_plan(execution_id: str) -> Plan:
    """Return the active plan for the given execution_id from database."""
    db = registry.get_db()
    plan_data = db.load_plan(execution_id)
    if plan_data is None:
        raise RuntimeError(
            f"No active plan for execution_id '{execution_id}'. "
            "Use plan(action='create') first."
        )
    return _dict_to_plan(plan_data)


def _ok(
    tool: str,
    reason: str,
    result: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> str:
    """Build a success response."""
    return tool_response(
        tool=tool,
        reason=reason or "",
        data={
            "result": result,
            "error": "",
            "metadata": metadata or {},
        },
    )


def _err(
    tool: str,
    reason: str,
    message: str,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Build an error response."""
    return tool_response(
        tool=tool,
        reason=reason or "",
        data={
            "result": "",
            "error": message,
            "metadata": metadata or {},
        },
    )


def _validate_required_fields(
    action: str, required: list[str], kwargs: dict[str, Any]
) -> str | None:
    """Validate that all required fields are present for an action.

    A required value counts as missing when it is absent, ``None``, or an
    empty collection (e.g. an empty ``steps`` / ``step_ids`` list).

    Returns:
        Error message if any field is missing, otherwise None.
    """
    for name in required:
        value = kwargs.get(name)
        if value is None or (isinstance(value, (list, str)) and len(value) == 0):
            return f"{name} is required for {action} action"
    return None
