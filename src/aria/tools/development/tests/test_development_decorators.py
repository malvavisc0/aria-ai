"""
Tests for development decorators module.

This module tests the decorators used for error handling
in Python runner operations.
"""

from aria.tools.development.decorators import with_runner_error_handling
from aria.tools.development.exceptions import PythonSecurityError


class TestWithRunnerErrorHandling:
    """Test suite for with_runner_error_handling decorator."""

    def test_security_error_handling(self):
        """Test handling of PythonSecurityError."""

        @with_runner_error_handling("test_operation")
        def security_violation(code: str) -> str:
            raise PythonSecurityError("Restricted operation detected")

        result = security_violation("import os")
        assert "error" in result.lower()
        assert "security" in result.lower() or "restricted" in result.lower()

    def test_unexpected_exception_handling(self):
        """Test handling of unexpected exceptions."""

        @with_runner_error_handling("test_operation")
        def unexpected_error(code: str) -> str:
            raise RuntimeError("Unexpected error")

        result = unexpected_error("test")
        assert "error" in result.lower()
