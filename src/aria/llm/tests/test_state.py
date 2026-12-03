"""Tests for aria.llm._state — thread_id injection into worker tool calls.

Verifies that ``_inject_thread_id`` populates ``thread_id`` on ``worker``
spawns dispatched through the ``ax`` unified tool from the per-turn
contextvar, does not clobber an explicitly provided value, and is a no-op
outside a turn context.

The agent's only registered tool is ``ax``; worker spawns are dispatched
as ``ax(family="worker", command="spawn", args={...})``.  The ``thread_id``
must be injected into the nested ``args`` dict, not the top-level
``tool_kwargs``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import MagicMock

from aria.core.context import current_thread_id
from aria.llm._state import _inject_thread_id


def _ax_worker_call(
    args: dict | None = None,
) -> MagicMock:
    """Build a fake ToolCall for ``ax(family="worker", ...)``."""
    ev = MagicMock()
    ev.tool_name = "ax"
    ev.tool_kwargs = {
        "reason": "spawning worker",
        "family": "worker",
        "command": "spawn",
        "args": dict(args or {}),
    }
    return ev


def _ax_call(family: str, kwargs: dict | None = None) -> MagicMock:
    """Build a fake ToolCall for ``ax`` with an arbitrary family."""
    ev = MagicMock()
    ev.tool_name = "ax"
    ev.tool_kwargs = {"reason": "test", "family": family, "command": "test"}
    ev.tool_kwargs.update(kwargs or {})
    return ev


@contextmanager
def _thread_id(tid: str | None) -> Iterator[None]:
    token = current_thread_id.set(tid)
    try:
        yield
    finally:
        current_thread_id.reset(token)


class TestInjectThreadId:
    """Tests for _inject_thread_id."""

    def test_injects_thread_id_into_args(self) -> None:
        """Populates args.thread_id when the worker spawn omits it."""
        with _thread_id("thread-abc"):
            ev = _ax_worker_call({"prompt": "do work", "expected": "result"})
            _inject_thread_id(ev)

        assert ev.tool_kwargs["args"]["thread_id"] == "thread-abc"

    def test_preserves_explicit_thread_id(self) -> None:
        """Does not overwrite an explicitly provided thread_id."""
        with _thread_id("session-thread"):
            ev = _ax_worker_call({"thread_id": "explicit-id"})
            _inject_thread_id(ev)

        assert ev.tool_kwargs["args"]["thread_id"] == "explicit-id"

    def test_ignores_non_worker_families(self) -> None:
        """Does not inject thread_id for non-worker ax families."""
        with _thread_id("thread-abc"):
            ev = _ax_call("shell", {"command": "ls"})
            _inject_thread_id(ev)

        assert "args" not in ev.tool_kwargs or "thread_id" not in ev.tool_kwargs.get(
            "args", {}
        )

    def test_ignores_non_ax_tools(self) -> None:
        """Does not inject thread_id for tools other than ax."""
        with _thread_id("thread-abc"):
            ev = MagicMock()
            ev.tool_name = "shell"
            ev.tool_kwargs = {"command": "ls"}
            _inject_thread_id(ev)

        assert "thread_id" not in ev.tool_kwargs

    def test_noop_without_turn_context(self) -> None:
        """Does not raise when no turn context is active (direct tool use)."""
        ev = _ax_worker_call({"prompt": "do work", "expected": "result"})
        _inject_thread_id(ev)

        assert "thread_id" not in ev.tool_kwargs["args"]

    def test_noop_when_context_has_no_thread_id(self) -> None:
        """Does not inject when the context has no thread_id set."""
        with _thread_id(None):
            ev = _ax_worker_call({"prompt": "do work", "expected": "result"})
            _inject_thread_id(ev)

        assert "thread_id" not in ev.tool_kwargs["args"]

    def test_creates_args_dict_if_missing(self) -> None:
        """Creates the args dict if the LLM omitted it entirely."""
        with _thread_id("thread-abc"):
            ev = MagicMock()
            ev.tool_name = "ax"
            ev.tool_kwargs = {
                "reason": "test",
                "family": "worker",
                "command": "spawn",
            }
            _inject_thread_id(ev)

        assert ev.tool_kwargs["args"]["thread_id"] == "thread-abc"
