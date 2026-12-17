"""Chunked file reading and line counting."""

from __future__ import annotations

from pathlib import Path

from loguru import logger

from aria.core.budget import scaled_chars
from aria.tools import Reason
from aria.tools.decorators import tool_function
from aria.tools.files._internals import _secure_resolve_path
from aria.tools.files._responses import _err, _ok
from aria.tools.files.constants import MAX_READ_LINE_CHARS, READ_CHUNK_CHARS
from aria.tools.files.decorators import with_file_operation_error_handling
from aria.tools.files.exceptions import FileOperationError, FileSecurityError


def _read_lines_streaming(
    file_path: Path,
    offset: int,
    length: int,
    max_chars: int | None = None,
) -> list[str]:
    """Read lines from file using streaming.

    Every call returns at most ``max_chars`` characters. The default
    (``READ_CHUNK_CHARS``, 8,000 at a 64K-token window) scales down with a
    smaller served context window so a page needs only a few small reads.
    A line longer than ``MAX_READ_LINE_CHARS`` (also context-scaled) is
    truncated with a notice. If a line would push the chunk past the
    budget it starts the next chunk instead (a single line larger than the
    whole budget is cut). The agent pages through the file with
    ``offset``/``length``.

    Args:
        file_path: Path to the file
        offset: Starting line number (0-indexed)
        length: Number of lines to read (0 = read all remaining)
        max_chars: Hard character budget for the returned lines. Defaults
            to the context-scaled ``READ_CHUNK_CHARS``.

    Returns:
        List[str]: Lines read from file (without newline characters)
    """
    if max_chars is None:
        max_chars = scaled_chars(READ_CHUNK_CHARS)
    line_cap = min(scaled_chars(MAX_READ_LINE_CHARS), max_chars)

    lines: list[str] = []
    used_chars = 0
    try:
        with open(file_path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i < offset:
                    continue
                if length > 0 and i >= offset + length:
                    break
                text = line.rstrip("\n\r")
                if len(text) > line_cap:
                    text = (
                        text[:line_cap] + f"\n[...line {i} truncated — "
                        f"{len(text) - line_cap:,} chars omitted.]"
                    )
                remaining = max_chars - used_chars
                if len(text) > remaining:
                    if lines:
                        break
                    # A single line larger than the whole budget: cut it so
                    # one read cannot exceed max_chars.
                    suffix = f"\n[...line {i} truncated to {max_chars:,} chars.]"
                    cut = max(0, max_chars - len(suffix))
                    text = text[:cut] + suffix
                lines.append(text)
                used_chars += len(text) + 1  # +1 for the newline between lines
        return lines
    except OSError as exc:
        raise FileOperationError(f"Failed to read file: {exc}") from exc


def _count_lines_efficiently(file_path: Path) -> int:
    """Memory-efficient line counting for large files.

    Reads file in chunks to avoid loading entire file into memory.
    Counts the number of lines the same way iteration over a text file
    does: every ``\\n`` starts a new line, and a final chunk that does
    not end with ``\\n`` still counts as its own line.

    Args:
        file_path: Path to the file to count lines for

    Returns:
        int: Number of lines in the file (0 for empty files)

    Raises:
        FileOperationError: If path is a directory or file cannot be read
    """
    if file_path.is_dir():
        raise FileOperationError(f"Path is a directory, not a file: {file_path}")

    count = 0
    last_byte = b""
    carry = b""
    try:
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                # Universal-newline counting: \r\n, \r, and \n all split
                # lines in text-mode iteration, so the counter must agree
                # or old-Mac-style files report fewer lines than reads
                # can ever return. A \r at a chunk boundary is carried
                # into the next one so a split \r\n pair is not counted
                # as two line breaks.
                data = carry + chunk
                carry = b"\r" if data.endswith(b"\r") else b""
                pairs = data.count(b"\r\n")
                # Lone \r (not part of a pair, not the deferred one).
                lone_cr = data.count(b"\r") - pairs - len(carry)
                count += data.count(b"\n") + lone_cr
                last_byte = chunk[-1:]
        # A deferred trailing \r still terminates the final line.
        if carry:
            count += 1
        # If the file is non-empty and doesn't end with a newline,
        # there is one more line that was not counted.
        if last_byte and last_byte not in (b"\n", b"\r"):
            count += 1
        return count
    except OSError as exc:
        raise FileOperationError(
            f"Failed to read file for line counting: {exc}"
        ) from exc


@tool_function(
    "read_file",
    error_handler=with_file_operation_error_handling,
)
def read_file(
    reason: Reason,
    file_name: str,
    offset: int | None = 0,
    length: int | None = 0,
    max_lines: int | None = 200,
) -> str:
    """Read file contents in chunks. Never reads an entire file at once.

    Args:
        reason: Required. Brief explanation of why you are reading this file.
        file_name: Absolute path to the file.
        offset: 0-indexed line offset to start from (default 0).
        length: Lines to read; 0 reads up to ``max_lines`` (default 0).
        max_lines: Hard cap on lines per call (default/max 200).

    Returns:
        JSON with lines/content, total_lines, has_more, next_offset.
    """
    offset_value = 0 if offset is None else offset
    length_value = 0 if length is None else length
    # Cap at the advertised maximum so a model-supplied value cannot read
    # the whole file in one call, defeating chunked reading.
    max_lines_value = max(1, min(200 if max_lines is None else max_lines, 200))

    if offset_value < 0:
        return _err(
            tool="read_file",
            reason=reason,
            message=(
                f"offset must be >= 0 (got {offset_value}); "
                "line offsets are 0-indexed from the start of the file"
            ),
            file_name=file_name,
        )
    if length_value < 0:
        return _err(
            tool="read_file",
            reason=reason,
            message=f"length must be >= 0 (got {length_value}); 0 reads to the max",
            file_name=file_name,
        )

    logger.info(
        f"Reading file: {file_name} (offset={offset_value}, length={length_value})"
    )

    try:
        resolved_path = _secure_resolve_path(file_name)

        total_lines = _count_lines_efficiently(resolved_path)

        # Always enforce chunked reading — cap lines to max_lines_value
        if offset_value == 0 and length_value == 0:
            lines_to_read = min(total_lines, max_lines_value)
        else:
            lines_to_read = length_value if length_value > 0 else max_lines_value
            lines_to_read = min(lines_to_read, max_lines_value)

        lines = _read_lines_streaming(resolved_path, offset_value, lines_to_read)
        lines_returned = len(lines)
        next_offset = offset_value + lines_returned
        has_more = next_offset < total_lines
        chars_returned = sum(len(line) for line in lines)

        data: dict[str, object] = {
            "file_name": file_name,
            "lines": lines,
            "offset": offset_value,
            "lines_returned": lines_returned,
            "chars_returned": chars_returned,
            "total_lines": total_lines,
            "has_more": has_more,
            "next_offset": next_offset if has_more else None,
            "mode": "chunked",
        }
        if has_more:
            # The file itself is the persisted artifact; metadata lets the
            # agent navigate it instead of receiving the whole file at once.
            data["hint"] = (
                f"Continue with offset={next_offset} to read more of {file_name}."
            )

        return _ok(
            tool="read_file",
            reason=reason,
            result=data,
            file_name=file_name,
        )

    except (FileOperationError, FileSecurityError):
        # Typed errors carry stable codes/how_to_fix; the decorator below
        # translates them without flattening.
        raise
    except Exception as exc:
        logger.exception(f"Unexpected error reading {file_name}")
        return _err(
            tool="read_file",
            reason=reason,
            message=str(exc),
            file_name=file_name,
        )
