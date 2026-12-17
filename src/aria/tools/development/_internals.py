"""
Internal helper functions for Python code execution.

This module contains private helper functions used by the main Python runner
module. These functions should not be imported directly by external modules.
"""

import io
import signal
import threading
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from typing import Any

from loguru import logger

from aria.tools import tool_error_response, utc_timestamp
from aria.tools._output import write_tool_output
from aria.tools.constants import MAX_TIMEOUT
from aria.tools.development.constants import RESTRICTED_BUILTINS
from aria.tools.development.exceptions import PythonArgumentsError

# Execution mutates process-global state (sys.argv, sys.stdout/stderr) and
# signal handlers, so concurrent python() calls must not overlap: each call
# would otherwise capture the other's output or restore the wrong argv.
_EXECUTION_LOCK = threading.Lock()


def _build_response(
    operation: str,
    reason: str = "",
    result: dict[str, Any] | None = None,
    **metadata_fields,
) -> str:
    """Build standardized response structure as JSON string.

    Args:
        operation: Name of the operation
        reason: The agent's stated reason for calling this tool
        result: Operation result data
        **metadata_fields: Additional metadata fields

    Returns:
        str: JSON formatted response string
    """
    from aria.tools import tool_response

    metadata: dict[str, Any] = {"timestamp": utc_timestamp()}
    metadata.update(metadata_fields)

    return tool_response(
        tool=operation,
        reason=reason,
        data={"result": result, "tool": operation},
        **metadata,
    )


def _error_response(
    operation: str,
    identifier: str,
    exc: Exception,
    reason: str = "",
) -> str:
    """Generate error response for Python runner operations.

    Args:
        operation: Name of the operation that failed
        identifier: Code snippet or filename involved in the operation
        exc: The exception that occurred
        reason: The agent's stated reason for calling this tool

    Returns:
        str: JSON formatted error response string
    """
    return tool_error_response(
        tool=operation,
        reason=reason,
        exc=exc,
        identifier=identifier,
    )


def _create_safe_globals() -> dict[str, Any]:
    """Create the execution namespace minus ``RESTRICTED_BUILTINS``.

    This is a convenience guard, not a security boundary: the code runs
    in-process with Aria's own privileges and can always re-import the
    real builtins.
    """
    if isinstance(__builtins__, dict):
        builtins_dict = __builtins__
    else:
        builtins_dict = __builtins__.__dict__

    safe_builtins = {
        name: builtin
        for name, builtin in builtins_dict.items()
        if name not in RESTRICTED_BUILTINS
    }

    logger.debug(
        f"Safe globals created with {len(safe_builtins)} builtins "
        f"(restricted: {sorted(RESTRICTED_BUILTINS)})"
    )

    return {"__builtins__": safe_builtins, "__name__": "__main__"}


@contextmanager
def _time_limit(seconds: float):
    """Context manager to enforce execution timeout.

    Args:
        seconds: Maximum execution time in seconds

    Raises:
        TimeoutError: If execution exceeds time limit

    Note:
        Signal-based interruption only works in the main thread. In a worker
        thread (where the dispatcher runs sync tools) execution cannot be cut
        short; the timeout is reported after the code returns instead.
    """
    import threading

    # Check if we're in the main thread
    is_main_thread = threading.current_thread() is threading.main_thread()

    if is_main_thread:

        def signal_handler(_signum, _frame):
            raise TimeoutError(f"Execution exceeded {seconds} second(s)")

        old_handler = signal.signal(signal.SIGALRM, signal_handler)
        signal.setitimer(signal.ITIMER_REAL, seconds)

        try:
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
    else:
        # Worker threads cannot receive SIGALRM and a Python thread cannot be
        # interrupted while running Python code, so the timeout cannot cut
        # execution short here. Keep running the code, but raise once it
        # returns if it overran the limit (mirrors the main-thread contract).
        expired = threading.Event()
        timer = threading.Timer(seconds, expired.set)
        timer.daemon = True
        timer.start()
        try:
            yield
        finally:
            timer.cancel()
        if expired.is_set():
            raise TimeoutError(f"Execution exceeded {seconds} second(s)")


def _capture_execution_output(
    code: str,
    safe_globals: dict[str, Any],
    timeout: int,
    filename: str = "<string>",
    argv: list[str] | None = None,
) -> tuple[str, str]:
    """Execute code in-process and capture stdout/stderr to files.

    Execution is serialized process-wide: it swaps ``sys.argv`` and the
    ``sys.stdout``/``sys.stderr`` streams, so overlapping calls would
    corrupt each other's capture.

    Args:
        code: Python code to execute
        safe_globals: Execution namespace
        timeout: Execution timeout in seconds
        filename: Filename for context (default: ``"<string>"``)
        argv: Custom sys.argv for the script (default: [filename])

    Returns:
        tuple: (stdout_file_path, stderr_file_path)

    Raises:
        TimeoutError: If execution exceeds timeout
        SystemExit: If the script calls ``sys.exit()`` — output is still
            persisted; the file paths are attached as ``stdout_file`` and
            ``stderr_file`` attributes on the exception.
        Exception: Any other exception raised during execution
    """
    import sys

    stdout_capture = io.StringIO()
    stderr_capture = io.StringIO()

    with _EXECUTION_LOCK:
        original_argv = sys.argv.copy()

        if argv is None:
            sys.argv = [filename]
        else:
            sys.argv = argv.copy()

        logger.debug(f"Executing code: {filename}")
        logger.debug(f"Set sys.argv to: {sys.argv}")

        try:
            with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                with _time_limit(timeout):
                    exec(code, safe_globals, safe_globals)  # noqa: S102 — the python tool's whole purpose
        except BaseException as exc:
            # Persist output even on exception (e.g. SystemExit) so the
            # agent can read any stdout/stderr produced before the error.
            setattr(
                exc,
                "stdout_file",
                write_tool_output("python", "stdout", stdout_capture.getvalue()),
            )
            setattr(
                exc,
                "stderr_file",
                write_tool_output("python", "stderr", stderr_capture.getvalue()),
            )
            raise
        finally:
            sys.argv = original_argv
            logger.debug(f"Restored sys.argv to: {sys.argv}")

    stdout_path = write_tool_output("python", "stdout", stdout_capture.getvalue())
    stderr_path = write_tool_output("python", "stderr", stderr_capture.getvalue())
    return stdout_path, stderr_path


def _validate_timeout(timeout: int | None) -> int:
    """Validate timeout parameter and return it narrowed to ``int``.

    Args:
        timeout: Timeout value to validate

    Returns:
        The validated timeout.

    Raises:
        PythonArgumentsError: If timeout is outside 1..MAX_TIMEOUT.
    """
    if timeout is None or timeout <= 0 or timeout > MAX_TIMEOUT:
        raise PythonArgumentsError(
            f"Invalid timeout: {timeout} (must be 1-{MAX_TIMEOUT} seconds)"
        )
    return timeout


def _read_file_safely(file_path: str) -> str:
    """Read file with proper error handling.

    Args:
        file_path: Path to file to read

    Returns:
        str: File contents

    Raises:
        FileNotFoundError: If file doesn't exist
        PermissionError: If file can't be read
        OSError: For other file reading errors
    """
    import os

    # Try to resolve the file path
    # First try as-is, then try with BASE_DIR prefix
    resolved_path = None

    if os.path.exists(file_path):
        resolved_path = file_path
    else:
        # Try with BASE_DIR prefix
        try:
            from aria.tools.constants import BASE_DIR

            potential_path = BASE_DIR / file_path
            if potential_path.exists():
                resolved_path = str(potential_path)
                logger.debug(f"Resolved {file_path} to {resolved_path} using BASE_DIR")
        except Exception as exc:
            logger.debug(f"BASE_DIR resolution skipped: {exc}")

    if resolved_path is None:
        logger.error(f"File not found: {file_path}")
        raise FileNotFoundError(f"File not found: {file_path}")

    try:
        with open(resolved_path, encoding="utf-8") as f:
            return f.read()
    except PermissionError:
        logger.error(f"Permission denied reading file: {resolved_path}")
        raise
    except Exception as e:
        logger.error(f"Error reading file {resolved_path}: {e}")
        raise OSError(f"Error reading file: {str(e)}") from e
