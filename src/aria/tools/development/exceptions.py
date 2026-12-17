"""
Custom exceptions for Python code execution and validation.

This module defines specific exceptions used throughout the Python runner
system to provide clear error information and proper exception handling.
"""

from aria.tools.errors import ToolError


class PythonRunnerError(ToolError):
    """Base exception for Python runner operations."""

    code = "PYTHON_RUNNER_ERROR"
    recoverable = False
    how_to_fix = "Check the Python code and try again."


class PythonArgumentsError(PythonRunnerError):
    """Raised when the caller passes malformed arguments to the tool."""

    code = "invalid_args"
    recoverable = True
    how_to_fix = "Pass exactly one of 'code' or 'file' and a valid timeout."


class PythonSecurityError(PythonRunnerError):
    """Raised when code attempts to violate security restrictions."""

    code = "SECURITY_VIOLATION"
    recoverable = False
    how_to_fix = "Remove restricted builtins (eval, exec, compile) from code."
