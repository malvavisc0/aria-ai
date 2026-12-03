"""Tests for the aria mcp CLI (JSON config add/list/remove)."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from aria.cli import mcp
from aria.core import mcp as core_mcp
from aria.core.mcp import load_servers

runner = CliRunner()


def _use_config(monkeypatch, tmp_path: Path) -> Path:
    config = tmp_path / "mcp.json"
    monkeypatch.setattr(core_mcp.Data, "path", tmp_path)
    monkeypatch.setattr(mcp, "config_path", lambda: config)
    return config


def test_add_stdio_writes_json(monkeypatch, tmp_path: Path) -> None:
    config = _use_config(monkeypatch, tmp_path)

    result = runner.invoke(
        app=mcp.app,
        args=[
            "add",
            "fs",
            "--command",
            "uvx mcp-server-fs ~",
            "--env",
            "TOKEN=abc",
        ],
    )

    assert result.exit_code == 0, result.output
    assert config.is_file()
    servers = load_servers(config)
    assert len(servers) == 1
    assert servers[0].name == "fs"
    assert servers[0].type == "stdio"
    assert servers[0].command == "uvx"
    assert servers[0].args == ("mcp-server-fs", "~")
    assert servers[0].env == {"TOKEN": "abc"}


def test_add_url_defaults_to_streamable_http(monkeypatch, tmp_path: Path) -> None:
    config = _use_config(monkeypatch, tmp_path)

    result = runner.invoke(
        mcp.app, ["add", "remote", "--url", "https://mcp.example.com/mcp"]
    )

    assert result.exit_code == 0, result.output
    servers = load_servers(config)
    assert servers[0].type == "streamable-http"
    assert servers[0].url == "https://mcp.example.com/mcp"


def test_add_rejects_duplicate_name_case_insensitive(
    monkeypatch, tmp_path: Path
) -> None:
    _use_config(monkeypatch, tmp_path)
    runner.invoke(mcp.app, ["add", "fs", "--command", "uvx mcp-server-fs ~"])

    result = runner.invoke(mcp.app, ["add", "FS", "--command", "uvx other"])

    assert result.exit_code == 1
    assert "already exists" in result.output


def test_add_requires_command_or_url(monkeypatch, tmp_path: Path) -> None:
    _use_config(monkeypatch, tmp_path)

    result = runner.invoke(mcp.app, ["add", "broken"])

    assert result.exit_code != 0
    assert "exactly one of" in result.output


@pytest.mark.parametrize("server_type", ["sse", "streamable-http"])
def test_remote_types_are_accepted(
    monkeypatch, tmp_path: Path, server_type: str
) -> None:
    config = _use_config(monkeypatch, tmp_path)

    result = runner.invoke(
        mcp.app,
        [
            "add",
            "remote",
            "--url",
            "https://example.com/mcp",
            "--type",
            server_type,
        ],
    )

    assert result.exit_code == 0, result.output
    assert load_servers(config)[0].type == server_type


def test_list_and_remove(monkeypatch, tmp_path: Path) -> None:
    _use_config(monkeypatch, tmp_path)
    runner.invoke(mcp.app, ["add", "fs", "--command", "uvx mcp-server-fs ~"])

    listed = runner.invoke(mcp.app, ["list"])
    assert listed.exit_code == 0
    assert "fs" in listed.output

    removed = runner.invoke(mcp.app, ["remove", "FS"])
    assert removed.exit_code == 0, removed.output
    assert load_servers() == []
