"""Process manager tool for background process management.

Provides full lifecycle control of background processes with support for
shell mode (pipes/redirects), custom working directories, environment
variables, signals, restart, and configurable concurrency limits.

Process state is persisted to ``data/processes.json`` so the manager
can track processes started by other invocations (e.g. CLI to agent).
stdout/stderr are redirected to log files so child processes survive
parent exit.
"""

from aria.tools import Reason, tool_response
from aria.tools.decorators import log_tool_call
from aria.tools.process.actions import (
    _action_list,
    _action_logs,
    _action_restart,
    _action_signal,
    _action_start,
    _action_status,
    _action_stop,
)


@log_tool_call
def process(
    reason: Reason,
    action: str,
    name: str | None = None,
    command: str | None = None,
    args: list[str] | None = None,
    timeout: int | None = None,
    working_dir: str | None = None,
    env: dict[str, str] | None = None,
    use_shell: bool | None = None,
    signal_name: str | None = None,
) -> str:
    """Manage long-running background processes.

    Actions: ``start``, ``stop``, ``status``, ``logs``, ``list``,
    ``restart``, ``signal``.

    Args:
        reason: Required. Brief explanation of why you are calling this tool.
        action: Process action to perform.
        name: Process name (required for most actions).
        command: Command to execute (required for ``start``).
        args: Optional command arguments when ``use_shell`` is False.
        timeout: Optional auto-kill timeout in seconds.
        working_dir: Working directory for the process.
        env: Additional environment variables.
        use_shell: Execute through the system shell. ``None`` means
            "unspecified": ``start`` treats it as False, ``restart`` keeps
            the stored value, and an explicit False overrides it.
        signal_name: Signal to send for ``action="signal"``.

    Returns:
        JSON with action-specific process data.
    """
    action = action.lower().strip()

    actions = {
        "start": lambda: _action_start(
            reason, name, command, args, timeout, working_dir, env, use_shell
        ),
        "stop": lambda: _action_stop(reason, name),
        "status": lambda: _action_status(reason, name),
        "logs": lambda: _action_logs(reason, name),
        "list": lambda: _action_list(reason),
        "restart": lambda: _action_restart(
            reason, name, timeout, working_dir, env, use_shell
        ),
        "signal": lambda: _action_signal(reason, name, signal_name),
    }

    handler = actions.get(action)
    if handler is None:
        return tool_response(
            tool="process",
            reason=reason,
            data={
                "error": f"Unknown action '{action}'. "
                f"Valid: {', '.join(actions.keys())}",
            },
        )
    return handler()
