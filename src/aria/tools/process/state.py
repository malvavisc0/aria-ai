"""Process-state persistence and log cleanup for the process manager tool.

Process state is persisted to ``data/processes.json`` so the manager
can track processes started by other invocations (e.g. CLI to agent).
stdout/stderr are redirected to log files so child processes survive
parent exit.
"""

from aria.config.folders import Data, Debug
from aria.server.process_utils import load_state, save_state

# State file for cross-invocation persistence
_STATE_FILE = Data.path / "processes.json"

# Directory for stdout/stderr log files — under ~/.aria/logs/processes/
_LOG_DIR = Debug.path / "processes"


def _load_processes() -> dict[str, dict]:
    """Load persisted process entries from disk.

    Dead processes are kept in state so logs remain accessible.
    """
    state = load_state(_STATE_FILE)
    return dict(state.get("processes", {}))


def _save_processes(entries: dict[str, dict]) -> None:
    """Persist process entries to disk."""
    save_state(_STATE_FILE, {"processes": entries})


def _cleanup_logs(name: str) -> None:
    """Remove log files for a process."""
    for suffix in (".log", ".err"):
        log_file = _LOG_DIR / f"{name}{suffix}"
        try:
            if log_file.exists():
                log_file.unlink()
        except OSError:
            pass
