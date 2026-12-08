"""Tests for per-user research-report access control."""

from __future__ import annotations

import pytest

from aria.config.folders import Workspace
from aria.tools.files._internals import _secure_resolve_path
from aria.tools.files.exceptions import FileSecurityError
from aria.tools.identity import reset_current_user, set_current_user, storage_key


def test_reports_are_private_to_owner(monkeypatch, tmp_path):
    monkeypatch.setattr(Workspace, "path", tmp_path)
    other = tmp_path / "reports" / storage_key("bob")
    other.mkdir(parents=True)
    other_file = other / "report.md"
    other_file.write_text("secret")

    token = set_current_user("alice")
    try:
        with pytest.raises(FileSecurityError):
            _secure_resolve_path(str(other_file))

        own = tmp_path / "reports" / storage_key("alice")
        own.mkdir(parents=True)
        own_file = own / "report.md"
        own_file.write_text("mine")
        assert _secure_resolve_path(str(own_file)) == own_file
    finally:
        reset_current_user(token)
