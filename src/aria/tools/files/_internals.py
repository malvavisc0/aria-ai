"""
Internal helper functions for file operations.

This module contains private helper functions used by the main file operations
module. These functions should not be imported directly by external modules.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from loguru import logger

from aria.config.folders import Workspace
from aria.tools import safe_json, utc_timestamp
from aria.tools.constants import BASE_DIR, MAX_FILE_SIZE
from aria.tools.files.constants import (
    BLOCKED_EXTENSIONS,
    BLOCKED_PATTERNS,
    MAX_CHUNK_SIZE,
    MAX_LINE_LENGTH,
)
from aria.tools.files.exceptions import FileOperationError, FileSecurityError
from aria.tools.identity import get_current_user, storage_key


def _looks_like_argument_error(exc: TypeError) -> bool:
    """Distinguish malformed tool-call kwargs from real TypeError bugs."""
    text = str(exc)
    return (
        "missing" in text
        or "unexpected keyword" in text
        or "positional argument" in text
    )


def _error_response(
    operation: str,
    file_name: str,
    exc: Exception,
    reason: str = "",
    accepted_args: list[str] | None = None,
) -> str:
    """Generate secure error response without information disclosure.

    Args:
        operation: The operation that failed
        file_name: The file name involved in the operation
        exc: The exception that occurred
        reason: The agent's stated reason for calling this tool
        accepted_args: Parameters the tool accepts, used to make malformed
            tool-call errors actionable for the model

    Returns:
        str: JSON formatted error response
    """
    # Extract error metadata from exception
    error_code = getattr(exc, "code", type(exc).__name__.upper())
    recoverable = getattr(exc, "recoverable", False)
    how_to_fix = getattr(exc, "how_to_fix", None)

    if isinstance(exc, TypeError) and _looks_like_argument_error(exc):
        # Malformed tool-call arguments (missing or extra fields) are the
        # model's most common failure mode; tell it exactly what to pass.
        # Real TypeError bugs must not be mislabeled as the model's fault.
        error_code = "INVALID_ARGS"
        error_msg = f"Invalid arguments for {operation}: {exc}"
        recoverable = True
        how_to_fix = "Retry with a JSON object containing the tool's arguments"
        if accepted_args:
            how_to_fix += f": {', '.join(accepted_args)}."
        else:
            how_to_fix += "."
        logger.warning(f"Invalid tool arguments for {file_name}: {exc}")
    elif isinstance(exc, FileSecurityError):
        error_msg = f"Security validation failed: {str(exc)}"
        logger.warning(f"Security validation failed for {file_name}: {exc}")
    elif isinstance(exc, FileOperationError):
        error_msg = f"File operation failed: {str(exc)}"
        logger.error(f"File operation failed for {file_name}: {exc}")
    elif isinstance(exc, OSError):
        error_msg = "File access denied or not found"
        logger.warning(f"File access denied for {file_name}")
    else:
        error_msg = f"Unexpected error: {str(exc)}"
        logger.error(f"Unexpected error for {file_name}: {exc}")

    # Build error block with standard fields
    error_block = {
        "code": error_code,
        "message": error_msg,
        "type": type(exc).__name__,
        "recoverable": recoverable,
    }
    if how_to_fix:
        error_block["how_to_fix"] = how_to_fix

    response = {
        "status": "error",
        "tool": operation,
        "reason": reason or f"unspecified_{operation}_operation",
        "timestamp": utc_timestamp(),
        "data": {"error": error_block},
    }

    return safe_json(response)


def _validate_filename(file_name: str) -> None:
    if not file_name or not isinstance(file_name, str):
        raise FileSecurityError("Invalid file name provided")
    if ".." in file_name:
        raise FileSecurityError("Path traversal attempt detected in file name")
    if any(pattern in file_name for pattern in BLOCKED_PATTERNS):
        raise FileSecurityError("File name contains blocked patterns")


def _validate_numeric_params(chunk_size: int, offset: int, length: int) -> None:
    if chunk_size > MAX_CHUNK_SIZE:
        raise FileSecurityError(f"chunk_size must be between 1 and {MAX_CHUNK_SIZE}")
    if offset < 0 or length < 0:
        raise FileSecurityError("Negative offset or length not allowed")


def _validate_content(contents: str | None) -> None:
    if not contents:
        return
    if len(contents) > MAX_FILE_SIZE:
        raise FileSecurityError(
            f"Content size {len(contents)} exceeds limit: {MAX_FILE_SIZE}"
        )


def _validate_line_lengths(new_lines: list[str] | None) -> None:
    if not new_lines:
        return
    for line in new_lines:
        line_length = len(line)
        if line_length > MAX_LINE_LENGTH:
            raise FileSecurityError(
                f"Line length {line_length} exceeds limit: {MAX_LINE_LENGTH}"
            )


def _validate_inputs(
    file_name: str,
    chunk_size: int = 0,
    offset: int = 0,
    length: int = 0,
    contents: str | None = None,
    new_lines: list[str] | None = None,
) -> None:
    """Comprehensive input validation for file operations.

    Validates file name, size limits, and content parameters to prevent
    security vulnerabilities and resource exhaustion.

    Args:
        file_name: Name of the file to validate
        chunk_size: Size of chunks for operations (default: 0)
        offset: Offset for file operations (default: 0)
        length: Length of operations (default: 0)
        contents: File content to validate (default: None)
        new_lines: List of new lines to validate (default: None)

    Raises:
        FileSecurityError: If validation fails due to security violations
    """
    _validate_filename(file_name)
    _validate_numeric_params(chunk_size, offset, length)
    _validate_content(contents)
    _validate_line_lengths(new_lines)


def _enforce_base_dir(file_path: Path, base_dir_resolved: Path, enforce: bool) -> None:
    # is_relative_to compares path components, so a sibling directory like
    # /base-evil/ never passes the way a string prefix check would let it.
    if enforce and not file_path.is_relative_to(base_dir_resolved):
        raise FileSecurityError("Path traversal attempt detected")


def _check_blocked_extension(file_path: Path) -> None:
    suffix = file_path.suffix.lower()
    if file_path.suffix and suffix in BLOCKED_EXTENSIONS:
        raise FileSecurityError(f"File type not allowed: {file_path.suffix}")


def _is_foreign_report(path: Path) -> bool:
    """True when *path* lies under another user's research reports.

    Searches and trees walk the workspace root, which contains every
    user's ``reports/<owner>/`` subtree; each candidate is filtered so a
    search rooted above ``reports/`` cannot read another user's files.
    """
    reports_root = (Workspace.path / "reports").resolve()
    # Resolve symlinks too: a link inside the workspace must not bypass the
    # owner check by having a non-report lexical path.
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(reports_root)
    except ValueError:
        return False
    return bool(relative.parts) and relative.parts[0] != storage_key(get_current_user())


def _enforce_report_owner(path: Path) -> None:
    """Keep research reports private to their owning user."""
    if _is_foreign_report(path):
        raise FileSecurityError("Research reports are private to their owner")


def _default_dir(path: str | None) -> str:
    """Map the omitted or ``"."`` directory default to the workspace root.

    ``search_files`` documents ``path`` as an absolute directory whose
    default is the current workspace; every other relative path stays
    rejected by :func:`_secure_resolve_path`.
    """
    if not path or path == ".":
        return str(BASE_DIR)
    return path


def _secure_resolve_path(
    file_name: str, check_exists: bool = True, enforce_base_dir: bool = False
) -> Path:
    """Secure path resolution with validation.

    Resolves file path while validating file type restrictions.
    By default, paths can be anywhere on the filesystem.

    Args:
        file_name: Absolute path (e.g., /home/user/data/downloads/file.txt)
        check_exists: Whether to check if file exists (default: True)
        enforce_base_dir: If True, restrict paths to BASE_DIR (default: False)

    Returns:
        Path: Resolved absolute path to the file

    Raises:
        FileSecurityError: If path resolution fails due to security violations
        FileOperationError: If path is a directory or not absolute
    """
    try:
        base_dir_resolved = BASE_DIR.resolve()
        file_path = Path(file_name)
        if not file_path.is_absolute():
            raise FileOperationError(f"Path must be absolute: {file_name}")
        if file_path.is_symlink():
            raise FileSecurityError("Symlinks not allowed")
        file_path = file_path.resolve()
        _enforce_base_dir(file_path, base_dir_resolved, enforce_base_dir)
        _enforce_report_owner(file_path)
        if file_path.is_dir():
            raise FileOperationError(f"Path is a directory, not a file: {file_name}")
        _check_blocked_extension(file_path)
        if check_exists and not file_path.exists():
            raise FileOperationError(f"File not found: {file_name}")
        return file_path
    except (FileSecurityError, FileOperationError):
        raise
    except Exception as exc:
        raise FileSecurityError(f"Path resolution failed: {exc}") from exc


def _secure_resolve_dir(
    dir_name: str, enforce_base_dir: bool = False, check_exists: bool = True
) -> Path:
    """Secure directory path resolution.

    Directory can be anywhere on the filesystem by default.

    Args:
        dir_name: Name of the directory to resolve
        enforce_base_dir: If True, restrict paths to BASE_DIR (default: False)
        check_exists: Whether to check if directory exists (default: True)

    Returns:
        Path: Resolved absolute path to the directory

    Raises:
        FileSecurityError: If path resolution fails
    """
    try:
        # Resolve BASE_DIR to handle symlinks (macOS /var -> /private/var)
        base_dir_resolved = BASE_DIR.resolve()

        # Only accept absolute paths
        dir_path = Path(dir_name)
        if not dir_path.is_absolute():
            raise FileOperationError(f"Path must be absolute: {dir_name}")

        # Check for symlinks BEFORE resolving
        if dir_path.is_symlink():
            raise FileSecurityError("Symlinks not allowed")

        # Resolve the path
        dir_path = dir_path.resolve()
        _enforce_report_owner(dir_path)
        _enforce_base_dir(dir_path, base_dir_resolved, enforce_base_dir)

        # Check it's actually a directory if required
        if check_exists and not dir_path.is_dir():
            raise FileOperationError(f"Path is not a directory: {dir_name}")

        return dir_path
    except (FileSecurityError, FileOperationError):
        raise
    except Exception as exc:
        raise FileSecurityError(f"Path resolution failed: {exc}") from exc


def _create_backup(file_path: Path) -> Path | None:
    """Create backup of file before destructive operation.

    The previous backup (if any) is rotated to ``.backup.1`` first, so a
    run of edits keeps the state before the previous edit recoverable
    instead of overwriting it with the already-once-edited content.

    Args:
        file_path: Path to the file to backup

    Returns:
        Path to backup file, or None if backup failed
    """
    if not file_path.exists():
        return None

    backup_path = file_path.with_suffix(file_path.suffix + ".backup")
    previous_backup = file_path.with_suffix(file_path.suffix + ".backup.1")
    try:
        if backup_path.exists():
            shutil.move(str(backup_path), str(previous_backup))
        shutil.copy2(file_path, backup_path)
        logger.info(f"Created backup: {backup_path}")
        return backup_path
    except Exception as exc:
        logger.warning(f"Failed to create backup for {file_path}: {exc}")
        return None
