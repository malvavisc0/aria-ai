"""Console logging must never paint over the full-screen TUI."""

import logging

from aria.core.logging_setup import _silence_stdlib_console


def test_console_handlers_are_removed_and_last_resort_is_muted():
    root = logging.getLogger()
    original = list(root.handlers)
    try:
        root.handlers = []
        console = logging.StreamHandler()
        root.addHandler(console)

        _silence_stdlib_console()

        assert console not in root.handlers
        assert any(
            isinstance(handler, logging.NullHandler) for handler in root.handlers
        )
    finally:
        root.handlers = original


def test_file_handlers_are_preserved(tmp_path):
    root = logging.getLogger()
    original = list(root.handlers)
    file_handler = logging.FileHandler(tmp_path / "aria.log")
    try:
        root.handlers = []
        root.addHandler(file_handler)

        _silence_stdlib_console()

        assert file_handler in root.handlers
    finally:
        root.handlers = original
        file_handler.close()
