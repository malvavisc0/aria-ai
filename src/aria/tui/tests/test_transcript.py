"""Transcript streaming, table buffering, and alignment helpers."""

from __future__ import annotations

from textual.content import Content

from aria.tui.transcript import _MarkdownStream, _numeric_columns


class TestMarkdownStream:
    """Prose streams immediately; tables wait for their whole block."""

    def test_prose_is_returned_immediately(self) -> None:
        stream = _MarkdownStream()

        assert stream.feed("Hello ") == "Hello "
        assert stream.feed("world\n") == "world\n"

    def test_table_is_released_once_when_the_block_ends(self) -> None:
        stream = _MarkdownStream()

        assert stream.feed("Before\n") == "Before\n"
        assert stream.feed("| A | B |\n") == ""
        assert stream.feed("| --- | --- |\n") == ""
        assert stream.in_table is True
        assert stream.feed("| 1 | 2 |\n") == ""
        assert stream.feed("| 3 | 4 |\n") == ""

        released = stream.feed("\n")
        assert released == "| A | B |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |\n\n"
        assert stream.in_table is False

    def test_open_table_is_released_by_flush(self) -> None:
        stream = _MarkdownStream()
        stream.feed("| A | B |\n")
        stream.feed("| --- | --- |\n")
        stream.feed("| 1 | 2 |")

        assert stream.flush() == "| A | B |\n| --- | --- |\n| 1 | 2 |"

    def test_fenced_code_with_pipes_passes_through(self) -> None:
        stream = _MarkdownStream()

        assert stream.feed("```\n") == "```\n"
        assert stream.feed("a | b\n") == "a | b\n"
        assert stream.feed("```\n") == "```\n"

    def test_split_fence_token_is_held_not_flushed(self) -> None:
        """A fence token arriving without its newline must not be emitted.

        Emitting it without recording the fence would make the closing
        fence look like an opener, after which every following line is
        swallowed as code and prose tails stick until flush_all.
        """
        stream = _MarkdownStream()

        assert stream.feed("Here:\n```") == "Here:\n"
        assert stream.feed("\n| x | y |\n```\n") == ("```\n| x | y |\n```\n")
        assert stream.feed("After prose") == "After prose"

    def test_flush_resets_an_open_fence(self) -> None:
        """An unterminated fence must not swallow post-flush feeds."""
        stream = _MarkdownStream()
        stream.feed("```\ncode\n")

        stream.flush()

        assert stream.feed("prose after flush\n") == "prose after flush\n"

    def test_pipe_line_without_separator_is_prose(self) -> None:
        stream = _MarkdownStream()

        assert stream.feed("Use a | pipe\n") == ""
        assert stream.feed("and continue.\n") == "Use a | pipe\nand continue.\n"

    def test_partial_line_waits_behind_a_held_line(self) -> None:
        stream = _MarkdownStream()

        assert stream.feed("Use a | pipe\n") == ""
        assert stream.feed("and continue") == ""
        assert stream.feed(".\n") == "Use a | pipe\nand continue.\n"

    def test_partial_line_does_not_overtake_a_held_line(self) -> None:
        stream = _MarkdownStream()

        assert stream.feed("Use a | pipe\nNext") == ""
        assert stream.feed(" line.\n") == "Use a | pipe\nNext line.\n"

    def test_tail_after_a_closing_table_passes_through(self) -> None:
        stream = _MarkdownStream()
        stream.feed("| A | B |\n")
        stream.feed("| --- | --- |\n")

        assert stream.feed("| 1 | 2 |\n\nAfter") == (
            "| A | B |\n| --- | --- |\n| 1 | 2 |\n\nAfter"
        )
        assert stream.in_table is False

    def test_partial_line_waits_behind_an_open_table(self) -> None:
        stream = _MarkdownStream()
        stream.feed("| A | B |\n")
        stream.feed("| --- | --- |\n")
        assert stream.feed("| 1 | 2 |\n") == ""

        assert stream.feed("After") == ""
        assert stream.feed(" the table.\n") == (
            "| A | B |\n| --- | --- |\n| 1 | 2 |\nAfter the table.\n"
        )


class TestNumericColumns:
    """Currency-code columns are numeric and should be right-aligned."""

    def test_currency_code_columns_align(self) -> None:
        rows = [
            [Content("SEK 58,000"), Content("7.2 years")],
            [Content("DKK 49,000"), Content("9.2 years")],
        ]

        assert _numeric_columns(rows) == [True, True]

    def test_text_columns_do_not_align(self) -> None:
        rows = [
            [Content("Sweden"), Content("7.2 years")],
            [Content("Denmark"), Content("9.2 years")],
        ]

        assert _numeric_columns(rows) == [False, True]
