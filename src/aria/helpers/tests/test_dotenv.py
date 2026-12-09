from pathlib import Path

from aria.helpers.dotenv import parse_dotenv, write_dotenv


def test_parse_dotenv_preserves_values_and_raw_lines(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "# Header\nDEBUG = true  # comment\nARIA_SERVER_PORT = 9876\n\n",
        encoding="utf-8",
    )

    values, raw_lines = parse_dotenv(env_path)

    assert values == {"DEBUG": "true", "ARIA_SERVER_PORT": "9876"}
    assert raw_lines == [
        "# Header",
        "DEBUG = true  # comment",
        "ARIA_SERVER_PORT = 9876",
        "",
    ]


def test_write_dotenv_updates_existing_and_keeps_comments(
    tmp_path: Path,
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "DEBUG = true  # verbose\nARIA_SERVER_PORT = 9876\n# keep me\n",
        encoding="utf-8",
    )

    _, raw_lines = parse_dotenv(env_path)
    write_dotenv(
        env_path,
        values={"DEBUG": "false", "ARIA_SERVER_PORT": "9999"},
        raw_lines=raw_lines,
    )

    assert env_path.read_text(encoding="utf-8") == (
        "DEBUG = false  # verbose\nARIA_SERVER_PORT = 9999\n# keep me\n"
    )


def test_write_dotenv_appends_missing_keys(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text("DEBUG = true\n", encoding="utf-8")

    _, raw_lines = parse_dotenv(env_path)
    write_dotenv(
        env_path,
        values={"DEBUG": "false", "ARIA_SERVER_HOST": "0.0.0.0"},
        raw_lines=raw_lines,
    )

    assert env_path.read_text(encoding="utf-8") == (
        "DEBUG = false\n\nARIA_SERVER_HOST = 0.0.0.0\n"
    )


def test_parse_dotenv_missing_file_returns_empty(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    values, raw_lines = parse_dotenv(env_path)

    assert values == {}
    assert raw_lines == []


def test_parse_dotenv_value_with_spaces_before_comment(tmp_path: Path) -> None:
    """A quoted value may contain `` #``; the comment split must not eat it."""
    env_path = tmp_path / ".env"
    env_path.write_text('SECRET = "sk-abc #not-a-comment"\n', encoding="utf-8")

    values, _ = parse_dotenv(env_path)

    assert values == {"SECRET": "sk-abc #not-a-comment"}


def test_write_dotenv_quotes_value_with_spaces_before_comment(
    tmp_path: Path,
) -> None:
    """A written `` #`` value round-trips instead of becoming a comment."""
    env_path = tmp_path / ".env"
    env_path.write_text("SECRET = old\n", encoding="utf-8")

    _, raw_lines = parse_dotenv(env_path)
    write_dotenv(env_path, values={"SECRET": "sk-abc #keep"}, raw_lines=raw_lines)

    values, _ = parse_dotenv(env_path)
    assert values == {"SECRET": "sk-abc #keep"}


def test_write_dotenv_quotes_value_with_outer_whitespace(tmp_path: Path) -> None:
    """Leading/trailing whitespace survives a write/read round-trip."""
    env_path = tmp_path / ".env"

    write_dotenv(env_path, values={"TOKEN": " padded "}, raw_lines=[])

    values, _ = parse_dotenv(env_path)
    assert values == {"TOKEN": " padded "}
