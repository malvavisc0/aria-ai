"""Unified file read operations.

This module provides 4 unified read tools:
- read_file: Merges read_full_file + read_file_chunk
- file_info: Merges file_exists + get_file_info
- list_files: Merges list_files + get_directory_tree
- search_files: Merges search_files_by_name + search_in_files
"""

import mimetypes
from datetime import UTC, datetime

from loguru import logger
from pydantic import BaseModel, Field

from aria.tools import Reason
from aria.tools.decorators import tool_function
from aria.tools.files._internals import (
    _secure_resolve_dir,
    _secure_resolve_path,
)
from aria.tools.files._responses import _err, _ok
from aria.tools.files.decorators import with_file_operation_error_handling
from aria.tools.files.exceptions import FileOperationError
from aria.tools.files.listing import _format_permissions_symbolic, list_files
from aria.tools.files.read_ops import _count_lines_efficiently, read_file
from aria.tools.files.search_ops import search_files

__all__ = ["file_info", "list_files", "read_file", "search_files"]


class ReadFileSchema(BaseModel):
    """Schema exposed to the LLM for read_file."""

    reason: str = Field(
        description="Required. Brief explanation of why you are reading this file."
    )
    file_name: str = Field(
        description=(
            "Absolute path to the file to read (e.g. /home/user/project/file.txt)."
        )
    )
    offset: int | None = Field(
        default=0,
        description="0-indexed line number to start reading from (default: 0).",
    )
    length: int | None = Field(
        default=0,
        description=(
            "Number of lines to read. 0 = read up to max_lines from offset "
            "(default: 0)."
        ),
    )
    max_lines: int | None = Field(
        default=200,
        description="Maximum lines to return per call (default: 200, max: 200).",
    )


class FileInfoSchema(BaseModel):
    """Schema exposed to the LLM for file_info."""

    reason: str = Field(
        description=(
            "Required. Brief explanation of why you need this file's metadata."
        )
    )
    file_name: str = Field(
        description=(
            "Absolute path to the file or directory (e.g. /home/user/project/file.txt)."
        )
    )


class ListFilesSchema(BaseModel):
    """Schema exposed to the LLM for list_files."""

    reason: str = Field(
        description="Required. Brief explanation of why you are listing files."
    )
    pattern: str | None = Field(
        default="*",
        description="Glob filter pattern (default: '*'). E.g. '*.py', '*.txt'.",
    )
    recursive: bool | None = Field(
        default=False,
        description=(
            "If true, returns a directory tree structure "
            "instead of a flat list (default: false)."
        ),
    )
    max_depth: int | None = Field(
        default=3,
        description="Maximum recursion depth for tree view (default: 3).",
    )
    max_results: int | None = Field(
        default=100,
        description="Maximum files to return in flat list mode (default: 100).",
    )
    path: str | None = Field(
        default=".",
        description=(
            "Absolute directory path to list "
            "(e.g. /home/user/project). Default: current workspace."
        ),
    )


class SearchFilesSchema(BaseModel):
    """Schema exposed to the LLM for search_files."""

    reason: str = Field(
        description="Required. Brief explanation of why you are searching files."
    )
    pattern: str = Field(
        description=(
            "Regex pattern to match against filenames or file content "
            "depending on mode."
        )
    )
    mode: str | None = Field(
        default="name",
        description=(
            "'name' to match against filenames, 'content' to search inside "
            "file contents (default: 'name')."
        ),
    )
    file_pattern: str | None = Field(
        default="**/*",
        description="Glob filter for which files to search (default: '**/*').",
    )
    recursive: bool | None = Field(
        default=True,
        description="Search subdirectories recursively (default: true).",
    )
    max_results: int | None = Field(
        default=500,
        description="Maximum matches to return (default: 500).",
    )
    context_lines: int | None = Field(
        default=2,
        description="Lines of context around each match for content mode (default: 2).",
    )
    path: str | None = Field(
        default=".",
        description=(
            "Absolute directory path to search in "
            "(e.g. /home/user/project). Default: current workspace."
        ),
    )


@tool_function(
    "file_info",
    error_handler=with_file_operation_error_handling,
)
def file_info(reason: Reason, file_name: str) -> str:
    """Get metadata for a file or directory (size, type, permissions, timestamps).

    Returns:
        JSON with exists, is_file, is_directory, size_bytes,
        modified, permissions, mime_type.
    """
    logger.info(f"Getting file info for: {file_name}")

    try:
        try:
            resolved_path = _secure_resolve_path(file_name, check_exists=False)
        except FileOperationError:
            # If it fails (e.g., is a directory), try as a directory
            resolved_path = _secure_resolve_dir(file_name, check_exists=False)

        exists = resolved_path.exists()
        is_file = resolved_path.is_file() if exists else False
        is_directory = resolved_path.is_dir() if exists else False
        is_symlink = resolved_path.is_symlink() if exists else False

        result = {
            "file_name": file_name,
            "exists": exists,
            "is_file": is_file,
            "is_directory": is_directory,
            "is_symlink": is_symlink,
        }

        if exists and (is_file or is_directory):
            file_stats = resolved_path.stat()

            result.update(
                {
                    "size_bytes": file_stats.st_size,
                    "size_mb": round(file_stats.st_size / (1024 * 1024), 4),
                    "modified": datetime.fromtimestamp(
                        file_stats.st_mtime, tz=UTC
                    ).strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "created": datetime.fromtimestamp(
                        file_stats.st_ctime, tz=UTC
                    ).strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "permissions": _format_permissions_symbolic(file_stats.st_mode),
                    "mode_octal": oct(file_stats.st_mode)[-3:],
                }
            )

            if is_file:
                result.update(
                    {
                        "total_lines": _count_lines_efficiently(resolved_path),
                        "mime_type": mimetypes.guess_type(file_name)[0],
                    }
                )

        return _ok(
            tool="file_info",
            reason=reason,
            result=result,
            file_name=file_name,
        )

    except Exception as exc:
        return _err(
            tool="file_info",
            reason=reason,
            message=str(exc),
            file_name=file_name,
        )
