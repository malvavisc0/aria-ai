"""Unified file read operations.

This module provides 2 unified read tools:
- read_file: Read a file from ``offset`` for ``length`` lines (0 length
  reads up to ``max_lines``), with line numbers and metadata.
- search_files: Find files by name, search contents, or show a folder tree
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from aria.tools.files.read_ops import read_file
from aria.tools.files.search_ops import search_files

__all__ = ["read_file", "search_files"]


class ReadFileSchema(BaseModel):
    """Schema exposed to the LLM for read_file."""

    reason: str = Field(description="Why you are reading this file.")
    file_name: str = Field(
        description=(
            "Absolute path to the file to read (e.g. /home/user/project/file.txt)."
        )
    )
    offset: int | None = Field(
        default=0,
        description="Start line (0-indexed).",
    )
    length: int | None = Field(
        default=0,
        description="Lines to read; 0 = up to max_lines.",
    )
    max_lines: int | None = Field(
        default=200,
        description="Max lines (default: 200).",
    )


class SearchFilesSchema(BaseModel):
    """Schema exposed to the LLM for search_files."""

    reason: str = Field(description="Why search.")
    pattern: str = Field(
        default="",
        description="Regex on names or contents.",
    )
    mode: Literal["name", "content", "tree"] | None = Field(
        default="name",
        description="name | content | tree.",
    )
    file_pattern: str | None = Field(
        default="**/*",
        description="Glob (default: **/*).",
    )
    recursive: bool | None = Field(
        default=True,
        description="Subdirectories (default: true).",
    )
    max_results: int | None = Field(
        default=500,
        description="Max matches (default: 500).",
    )
    max_depth: int | None = Field(
        default=3,
        description="Tree depth (default: 3).",
    )
    context_lines: int | None = Field(
        default=2,
        description="Context lines (default: 2).",
    )
    path: str | None = Field(
        default=".",
        description="Absolute dir (default: workspace).",
    )
