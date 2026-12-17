"""Tests for per-user research-report access control."""

from __future__ import annotations

import re

import pytest

from aria.config.folders import Workspace
from aria.tools.files._internals import (
    _is_foreign_report,
    _secure_resolve_path,
)
from aria.tools.files.exceptions import FileSecurityError
from aria.tools.files.listing import _build_directory_tree
from aria.tools.files.search_ops import _search_content, _search_names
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


def test_search_above_reports_hides_foreign_reports(monkeypatch, tmp_path):
    """A search rooted at the workspace must not read other users' reports."""
    monkeypatch.setattr(Workspace, "path", tmp_path)
    (tmp_path / "notes.md").write_text("public content")
    other = tmp_path / "reports" / storage_key("bob")
    other.mkdir(parents=True)
    (other / "foreign.md").write_text("secret content")
    own = tmp_path / "reports" / storage_key("alice")
    own.mkdir(parents=True)
    (own / "own.md").write_text("public content")

    token = set_current_user("alice")
    try:
        assert not _is_foreign_report(own / "own.md")
        assert _is_foreign_report(other / "foreign.md")

        name_regex = re.compile(r"\.md$")
        names, _more = _search_names(
            tmp_path, name_regex, recursive=True, max_results=100
        )
        assert names == ["notes.md", f"reports/{storage_key('alice')}/own.md"]

        content_regex = re.compile("public")
        matches, _searched, _skipped, _more = _search_content(
            tmp_path,
            "**/*",
            content_regex,
            recursive=True,
            max_results=100,
            context_lines=0,
        )
        assert {m["file"] for m in matches} == {
            "notes.md",
            f"reports/{storage_key('alice')}/own.md",
        }
    finally:
        reset_current_user(token)


def test_tree_above_reports_hides_foreign_reports(monkeypatch, tmp_path):
    """The directory tree skips other users' report subtrees."""
    monkeypatch.setattr(Workspace, "path", tmp_path)
    (tmp_path / "notes.md").write_text("x")
    other = tmp_path / "reports" / storage_key("bob")
    other.mkdir(parents=True)
    (other / "foreign.md").write_text("x")

    token = set_current_user("alice")
    try:
        tree = _build_directory_tree(tmp_path, 0, 3)
        report_children = next(
            child
            for child in tree["children"]
            if child["name"] == "reports" and child["type"] == "directory"
        )
        assert report_children["children"] == []
    finally:
        reset_current_user(token)
