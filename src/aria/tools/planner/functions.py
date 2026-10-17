"""Planner toolset for agent execution planning.

Provides structured execution plans with step management capabilities.
Each plan is isolated by execution_id, allowing multiple concurrent
plan executions without interference.

All plans are persisted to the database - no in-memory caching.
"""

import inspect
from collections.abc import Callable
from typing import Any

from aria.tools import Reason
from aria.tools.decorators import log_tool_call

from .actions import (
    _action_add,
    _action_create,
    _action_get,
    _action_remove,
    _action_replace,
    _action_update,
)
from .actions_maintenance import (
    _action_cleanup,
    _action_delete,
    _action_list,
    _action_reorder,
)
from .plan_model import _err, _validate_required_fields

_ACTION_REGISTRY: dict[str, tuple[Callable[..., str], list[str]]] = {
    "create": (_action_create, ["task", "steps"]),
    "get": (_action_get, ["execution_id"]),
    "update": (_action_update, ["execution_id", "step_id"]),
    "add": (_action_add, ["execution_id", "description"]),
    "remove": (_action_remove, ["execution_id", "step_id"]),
    "replace": (_action_replace, ["execution_id", "step_id", "description"]),
    "reorder": (_action_reorder, ["execution_id", "step_ids"]),
    "list": (_action_list, []),
    "delete": (_action_delete, ["execution_id"]),
    "cleanup": (_action_cleanup, []),
}


@log_tool_call
def plan(
    reason: Reason,
    action: str,
    task: str | None = None,
    steps: list[str] | None = None,
    step_id: str | None = None,
    status: str | None = None,
    result: str | None = None,
    description: str | None = None,
    after_step_id: str | None = None,
    step_ids: list[str] | None = None,
    execution_id: str | None = None,
    agent_id: str = "default",
) -> str:
    """Create and manage ordered execution plans.

    Returns:
        JSON with the plan/step result and metadata (execution_id, action, success).
    """
    action = action.lower().strip()

    if action not in _ACTION_REGISTRY:
        return _err(
            tool="plan",
            reason=reason,
            message=(
                f"Unknown action '{action}'. Valid actions: "
                "create, get, update, add, remove, replace, reorder, "
                "list, delete, cleanup"
            ),
            metadata={
                "action": action,
                "success": False,
            },
        )

    handler, required_fields = _ACTION_REGISTRY[action]

    # Build kwargs dict from function parameters
    kwargs: dict[str, Any] = {
        "reason": reason,
        "task": task,
        "steps": steps,
        "step_id": step_id,
        "status": status,
        "result": result,
        "description": description,
        "after_step_id": after_step_id,
        "step_ids": step_ids,
        "execution_id": execution_id,
        "agent_id": agent_id,
    }

    # Validate required fields
    if error := _validate_required_fields(action, required_fields, kwargs):
        return _err(
            tool="plan",
            reason=reason,
            message=error,
            metadata={"action": action, "success": False},
        )

    # Call handler with only the parameters it declares.
    accepted = inspect.signature(handler).parameters
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in accepted}
    return handler(**filtered_kwargs)
