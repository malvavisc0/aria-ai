"""
Decorators for Python runner operations.

This module contains decorators used to add cross-cutting concerns like
error handling to Python code execution functions.
"""

from collections.abc import Callable
from functools import wraps

from loguru import logger

from aria.tools.development._internals import _error_response
from aria.tools.development.exceptions import (
    PythonRunnerError,
    PythonSecurityError,
)


def with_runner_error_handling(operation_name: str) -> Callable:
    """Decorator for standardized error handling in Python runner operations.

    Handles PythonRunnerError subclasses and general exceptions,
    returning properly formatted error responses.

    Args:
        operation_name: Name of the operation for error reporting

    Returns:
        Decorator function that wraps runner operations with error handling
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> str:
            # The ax dispatcher invokes tools with keyword arguments only;
            # keep the positional fallback for direct calls and tests.
            reason = kwargs.get("reason") or (
                args[0] if args and isinstance(args[0], str) else ""
            )

            identifier = kwargs.get("file") or kwargs.get("code") or ""
            if not identifier and len(args) > 1 and isinstance(args[1], str):
                identifier = args[1]
            if not identifier:
                identifier = "unknown"
            if isinstance(identifier, str) and len(identifier) > 50:
                identifier = identifier[:47] + "..."

            try:
                return func(*args, **kwargs)
            except PythonSecurityError as exc:
                logger.warning(f"Security violation in {operation_name}: {exc}")
                return _error_response(operation_name, identifier, exc, reason)
            except PythonRunnerError as exc:
                logger.error(f"Runner error in {operation_name}: {exc}")
                return _error_response(operation_name, identifier, exc, reason)
            except (FileNotFoundError, PermissionError, OSError) as exc:
                logger.error(f"File access error in {operation_name}: {exc}")
                return _error_response(operation_name, identifier, exc, reason)
            except Exception as exc:
                logger.exception(f"Unexpected error in {operation_name}")
                return _error_response(operation_name, identifier, exc, reason)

        return wrapper

    return decorator
