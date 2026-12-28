"""Python execution and syntax-check tools."""

import ast
import os
import traceback
from pathlib import Path
from typing import Any, cast

from loguru import logger

from aria.tools import Reason, tool_error_response
from aria.tools.constants import DEFAULT_TIMEOUT
from aria.tools.decorators import tool_function
from aria.tools.development._internals import (
    _build_response,
    _capture_execution_output,
    _create_safe_globals,
    _read_file_safely,
    _validate_timeout,
)
from aria.tools.development.decorators import with_runner_error_handling
from aria.tools.development.exceptions import PythonArgumentsError

# Keep the useful tail of a failed script's traceback inline; the full
# traceback can otherwise be dozens of frames for recursive code.
_MAX_TRACEBACK_CHARS = 2_000


def _has_content(file_path: str) -> bool:
    """Return True if *file_path* exists and has non-zero size."""
    return bool(file_path) and Path(file_path).stat().st_size > 0


def _setup_file_context(
    safe_globals: dict[str, Any], is_file: bool, filename: str
) -> None:
    """Populate ``__file__`` and ``__dir__`` when executing a file."""
    if not is_file:
        return
    safe_globals["__file__"] = os.path.abspath(filename)
    safe_globals["__dir__"] = os.path.dirname(os.path.abspath(filename))
    logger.debug(f"Set __file__ to: {safe_globals['__file__']}")


@tool_function(
    "python",
    error_handler=with_runner_error_handling,
)
def python(
    reason: Reason,
    code: str | None = None,
    file: str | None = None,
    args: list[str] | None = None,
    timeout: int | None = DEFAULT_TIMEOUT,
    check_only: bool = False,
) -> str:
    """Execute or validate Python code with captured output.

    Code runs in-process with Aria's own privileges; the restricted
    builtins (eval/exec/compile) are a convenience guard, not a security
    boundary. In a worker thread (the ax dispatcher) a hung snippet runs
    until it returns — the timeout is reported after the fact.

    When to use:
        - Run Python code snippets, scripts, or test files.
        - Use check_only=True to validate syntax without executing.
        - Do NOT use for shell commands (git, pip, npm) — use `shell`.

    Args:
        reason: Required. Brief explanation of why you are running this code.
        code: Python code string to execute or validate.
        file: Path to a Python file to execute or validate.
        args: CLI arguments for sys.argv (execution only).
        timeout: Max seconds (default: 30, capped at MAX_TIMEOUT (default 600)).
        check_only: If True, validate syntax without executing.

    Returns:
        JSON with result data (stdout_file, stderr_file, traceback, etc.).
    """
    if code is None and file is None:
        raise PythonArgumentsError("Provide exactly one of 'code' or 'file'.")
    if code is not None and file is not None:
        raise PythonArgumentsError("Provide exactly one of 'code' or 'file', not both.")

    if check_only:
        return _python_check(reason, code, file)
    else:
        return _python_execute(reason, code, file, args, timeout)


def _python_check(
    reason: str,
    code: str | None,
    file: str | None,
) -> str:
    """Validate Python syntax without executing."""
    filename, source = _resolve_execution_source(code, file)

    logger.info(f"Checking Python syntax for: {filename}")

    try:
        ast.parse(source, filename=filename)
        logger.info(f"Syntax validation passed for: {filename}")
        return _build_response(
            operation="python",
            reason=reason,
            result={"valid": True, "message": "Syntax is valid"},
            filename=filename,
            source="code" if code is not None else "file",
        )

    except SyntaxError as e:
        logger.error(f"Syntax error in {filename} at line {e.lineno or 0}: {e.msg}")
        return _build_response(
            operation="python",
            reason=reason,
            result={
                "valid": False,
                "error_type": "SyntaxError",
                "message": e.msg or "Syntax error",
                "line_number": e.lineno,
                "column": e.offset,
                "text": e.text.rstrip() if e.text else None,
            },
            filename=filename,
            source="code" if code is not None else "file",
        )


def _error_response(
    exc: Exception,
    filename: str,
    timeout: int,
    source: str,
    error_type: str | None = None,
    security_note: str | None = None,
    reason: str = "",
    stdout_file: str = "",
    stderr_file: str = "",
) -> str:
    """Build the standard error envelope for a failed Python execution.

    A failed execution must report ``status=error`` like every other
    tool failure, with the run's context (files, note) attached.

    Args:
        exc: The exception that occurred.
        filename: Source file or block name.
        timeout: Execution timeout in seconds.
        source: 'code' or 'file'.
        error_type: Override label recorded in the context.
        security_note: Optional security-related note.
        reason: The agent's stated reason for the call.
        stdout_file: Persisted stdout from the failed run, if any.
        stderr_file: Persisted stderr from the failed run, if any.

    Returns:
        JSON response string.
    """
    tb = traceback.format_exc()
    if len(tb) > _MAX_TRACEBACK_CHARS:
        tb = "…" + tb[-(_MAX_TRACEBACK_CHARS - 1) :]
    context: dict[str, Any] = {
        "filename": filename,
        "timeout": timeout,
        "source": source,
        "traceback": tb,
    }
    if error_type:
        context["error_type"] = error_type
    if security_note:
        context["security_note"] = security_note
    if stdout_file:
        context["stdout_file"] = stdout_file
    if stderr_file:
        context["stderr_file"] = stderr_file
    return tool_error_response(tool="python", reason=reason, exc=exc, **context)


# Exception type -> (error_type label, optional security note).
_EXECUTION_ERRORS: dict[type[Exception], tuple[str, str | None]] = {
    TimeoutError: ("TimeoutError", None),
    NameError: ("NameError", "This may be due to restricted builtins"),
    ImportError: ("ImportError", "Check the module name and that it is installed"),
}


def _dispatch_execution_error(
    exc: Exception,
    filename: str,
    timeout: int,
    source: str,
    reason: str = "",
) -> str:
    """Build the error response for a failed Python execution."""
    error_type, security_note = type(exc).__name__, None
    for exc_type, (label, note) in _EXECUTION_ERRORS.items():
        if isinstance(exc, exc_type):
            error_type, security_note = label, note
            break
    logger.error(f"{error_type} in {filename}: {exc}")
    return _error_response(
        exc,
        filename,
        timeout,
        source,
        error_type=error_type,
        security_note=security_note,
        reason=reason,
        stdout_file=getattr(exc, "stdout_file", ""),
        stderr_file=getattr(exc, "stderr_file", ""),
    )


def _system_exit_response(
    exc: SystemExit,
    filename: str,
    timeout: int,
    source: str,
    stdout_file: str = "",
    stderr_file: str = "",
    reason: str = "",
) -> str:
    """Build the response for a script that called ``sys.exit()``."""
    exit_code = exc.code if exc.code is not None else 0
    logger.info(f"Script exited with code {exit_code} in {filename}")
    message = (
        "Script completed successfully"
        if exit_code == 0
        else f"Script exited with code {exit_code}"
    )
    result: dict[str, Any] = {
        "success": exit_code == 0,
        "exit_code": exit_code,
        "message": message,
    }
    if _has_content(stdout_file):
        result["stdout_file"] = stdout_file
    if _has_content(stderr_file):
        result["stderr_file"] = stderr_file
    return _build_response(
        operation="python",
        reason=reason,
        result=result,
        filename=filename,
        timeout=timeout,
        source=source,
    )


def _resolve_execution_source(
    code: str | None,
    file: str | None,
) -> tuple[str, str]:
    """Return the ``(filename, source)`` pair for a python() call."""
    if file is not None:
        return file, _read_file_safely(file)
    return "<block>", cast(str, code)


def _python_execute(
    reason: str,
    code: str | None,
    file: str | None,
    args: list[str] | None,
    timeout: int | None,
) -> str:
    """Execute Python code or file."""
    is_file = file is not None
    source_kind = "file" if is_file else "code"
    filename, source = _resolve_execution_source(code, file)

    logger.info(f"Executing Python {source_kind}: {filename} (timeout={timeout}s)")

    timeout = _validate_timeout(timeout)

    if file is not None:
        filename = os.path.abspath(file)

    safe_globals = _create_safe_globals()
    _setup_file_context(safe_globals, is_file, filename)

    try:
        stdout_file, stderr_file = _capture_execution_output(
            source,
            safe_globals,
            timeout,
            filename,
            args,
        )

        result: dict[str, Any] = {
            "success": True,
            "exit_code": 0,
        }
        if _has_content(stdout_file):
            result["stdout_file"] = stdout_file
        if _has_content(stderr_file):
            result["stderr_file"] = stderr_file

        logger.info(f"{source_kind.capitalize()} executed successfully: {filename}")

        return _build_response(
            operation="python",
            reason=reason,
            result=result,
            filename=filename,
            timeout=timeout,
            source=source_kind,
        )

    except SystemExit as e:
        return _system_exit_response(
            e,
            filename,
            timeout,
            source_kind,
            stdout_file=getattr(e, "stdout_file", ""),
            stderr_file=getattr(e, "stderr_file", ""),
            reason=reason,
        )

    except Exception as e:
        return _dispatch_execution_error(e, filename, timeout, source_kind, reason)
