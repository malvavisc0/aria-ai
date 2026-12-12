"""Tests for tool output retention cleanup."""

import os
from datetime import datetime, timedelta

from aria.tools._output import cleanup_old_files


def test_cleanup_removes_only_expired_files(tmp_path):
    old_file = tmp_path / "old.txt"
    new_file = tmp_path / "new.txt"
    old_file.write_text("old")
    new_file.write_text("new")

    old_time = (datetime.now() - timedelta(days=10)).timestamp()
    os.utime(old_file, (old_time, old_time))

    cleanup_old_files(tmp_path, days=7)

    assert not old_file.exists()
    assert new_file.exists()
