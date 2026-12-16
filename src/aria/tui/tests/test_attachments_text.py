"""Tests for @path parsing in TUI prompts."""

from __future__ import annotations

from pathlib import Path

from aria.tui.app import _attachments_from_text


def test_quoted_mention_with_spaces_is_detected(tmp_path: Path) -> None:
    pdf = tmp_path / "my report.pdf"
    pdf.write_bytes(b"%PDF")
    assert _attachments_from_text(f'what is this pdf about "@{pdf}"') == [str(pdf)]


def test_at_quote_form_is_detected(tmp_path: Path) -> None:
    pdf = tmp_path / "my report.pdf"
    pdf.write_bytes(b"%PDF")
    assert _attachments_from_text(f'read @"{pdf}" please') == [str(pdf)]


def test_plain_mention_and_missing_files_are_ignored() -> None:
    assert _attachments_from_text("ping @someone about /tmp/nope.pdf") == []


def test_bare_mention_with_spaces_is_detected(tmp_path: Path) -> None:
    pdf = tmp_path / "12-14-26 - EIN Letter - Teneq Consulting LLC.pdf"
    pdf.write_bytes(b"%PDF")
    assert _attachments_from_text(f"what is this pdf about @{pdf}") == [str(pdf)]


def test_bare_mention_followed_by_question_mark(tmp_path: Path) -> None:
    pdf = tmp_path / "my doc.pdf"
    pdf.write_bytes(b"%PDF")
    assert _attachments_from_text(f"what is @{pdf}?") == [str(pdf)]


def test_two_bare_mentions_with_spaces_are_both_detected(tmp_path: Path) -> None:
    one = tmp_path / "first file.pdf"
    two = tmp_path / "second file.md"
    one.write_bytes(b"%PDF")
    two.write_text("x")
    text = f"compare @{one} with @{two} for me"
    assert _attachments_from_text(text) == [str(one), str(two)]
