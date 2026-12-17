"""Read and write .env files while preserving comments and ordering."""

from __future__ import annotations

import re
from pathlib import Path

# Values are everything after `=` up to an optional `#` comment that is
# preceded by whitespace. A bare `#` (e.g. inside `sk-abc#secret`) is part
# of the value — shell-style .env files have no quoting to disambiguate,
# so python-dotenv's semantics are mirrored. A quoted value may contain
# ` # ` (it is taken whole up to the closing quote), which is why the
# quoted form is matched before the comment split can consume it.
_LINE_RE = re.compile(
    r"^(?:export\s+)?(?P<key>[A-Z_][A-Z0-9_]*)\s*=\s*"
    r"(?:(?P<quoted>\"[^\"]*\"|'[^']*')"
    r"|(?P<value>.*?))(?:\s+#\s*(?P<comment>.*))?$"
)


def _unquote(value: str) -> str:
    """Strip matching surrounding quotes from a .env value."""
    stripped = value.strip()
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in ("'", '"'):
        return stripped[1:-1]
    return stripped


def parse_dotenv(path: Path) -> tuple[dict[str, str], list[str]]:
    """Parse a .env file into ``(values, raw_lines)``.

    ``raw_lines`` preserves comments/blank lines for round-trip writes.
    """
    if not path.exists():
        return {}, []

    values: dict[str, str] = {}
    raw_lines: list[str] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        raw_lines.append(line)
        match = _LINE_RE.match(line.strip())
        if match:
            values[match.group("key")] = _unquote(
                match.group("quoted") or match.group("value")
            )

    return values, raw_lines


def _format_value(value: str) -> str:
    """Quote a value that would not round-trip bare.

    A value containing `` #`` would be read back as a comment, and one
    with outer whitespace would be trimmed away — double quotes preserve
    both, matching what python-dotenv writes.
    """
    if " #" in value or value != value.strip():
        return f'"{value}"'
    return value


def _format_existing_line(key: str, new_value: str, comment: str | None) -> str:
    if comment:
        return f"{key} = {_format_value(new_value)}  # {comment}"
    return f"{key} = {_format_value(new_value)}"


def _replace_known_keys(
    raw_lines: list[str], values: dict[str, str]
) -> tuple[list[str], set[str]]:
    out: list[str] = []
    seen: set[str] = set()
    for line in raw_lines:
        # Match on the stripped line, exactly like parse_dotenv: an indented
        # KEY = value line must still be replaced in place instead of being
        # skipped and re-appended as a duplicate.
        match = _LINE_RE.match(line.strip())
        if not match or match.group("key") not in values:
            out.append(line)
            continue
        key = match.group("key")
        seen.add(key)
        out.append(_format_existing_line(key, values[key], match.group("comment")))
    return out, seen


def _append_missing_keys(
    out: list[str], values: dict[str, str], seen: set[str]
) -> list[str]:
    missing = [k for k in values if k not in seen]
    if not missing:
        return out
    if out and out[-1].strip():
        out.append("")
    for key in missing:
        out.append(f"{key} = {_format_value(values[key])}")
    return out


def write_dotenv(path: Path, values: dict[str, str], raw_lines: list[str]) -> None:
    """Write updated values into a .env while preserving structure.

    Existing key lines are updated in-place (comments stay), unknown lines are
    untouched, and missing keys from ``values`` are appended at the end.
    """
    out, seen = _replace_known_keys(raw_lines, values)
    out = _append_missing_keys(out, values, seen)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
