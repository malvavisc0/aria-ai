"""Unified file read operations.

This module provides 2 unified read tools:
- read_file: Read a file from ``offset`` for ``length`` lines (0 length
  reads up to ``max_lines``), with line numbers and metadata.
- search_files: Find files by name, search contents, or show a folder tree
"""

from typing import Literal

from pydantic import BaseModel, Field

from aria.tools.files.read_ops import read_file
from aria.tools.files.search_ops import search_files

__all__ = ["read_file", "search_files"]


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


class SearchFilesSchema(BaseModel):
    """Schema exposed to the LLM for search_files."""

    reason: str = Field(
        description="Required. Brief explanation of why you are searching files."
    )
    pattern: str = Field(
        default="",
        description=(
            "Regex on file names (mode='name') or file contents (mode='content'). "
            "Empty in name mode lists every file. Ignored in tree mode."
        ),
    )
    mode: Literal["name", "content", "tree"] | None = Field(
        default="name",
        description=(
            "'name' = match file names, 'content' = search inside files, "
            "'tree' = show the folder structure (default: 'name')."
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
        default=200,
        description="Maximum matches to return (default: 200, max: 200).",
    )
    max_depth: int | None = Field(
        default=3,
        description="Folder depth for tree mode (default: 3, max: 10).",
    )
    context_lines: int | None = Field(
        default=2,
        description=(
            "Lines of context around each match for content mode (default: 2, max: 5)."
        ),
    )
    path: str | None = Field(
        default=".",
        description=(
            "Absolute directory path to search in "
            "(e.g. /home/user/project). Default: current workspace."
        ),
    )
