"""Tests for the Obscura release download helpers."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path
from unittest.mock import patch

import pytest

from aria.scripts.obscura import (
    _extract_binary,
    _get_platform_asset_name,
    _parse_checksum,
    _sha256,
    download_obscura,
)

ASSET = "obscura-x86_64-linux-stealth.tar.gz"
GOOD_DIGEST = "a" * 64


class TestPlatformAsset:
    """Asset names must match the Obscura release naming scheme."""

    @pytest.mark.parametrize(
        ("system", "machine", "expected"),
        [
            ("Linux", "x86_64", "obscura-x86_64-linux-stealth.tar.gz"),
            ("Linux", "aarch64", "obscura-aarch64-linux-stealth.tar.gz"),
            ("Darwin", "arm64", "obscura-aarch64-macos-stealth.tar.gz"),
            ("Darwin", "x86_64", "obscura-x86_64-macos-stealth.tar.gz"),
        ],
    )
    def test_known_platforms(self, system: str, machine: str, expected: str) -> None:
        with (
            patch("aria.scripts.obscura.platform.system", return_value=system),
            patch("aria.scripts.obscura.platform.machine", return_value=machine),
        ):
            assert _get_platform_asset_name() == expected

    def test_unsupported_platform(self) -> None:
        with patch("aria.scripts.obscura.platform.system", return_value="Windows"):
            assert _get_platform_asset_name() is None


class TestChecksum:
    """SHA256SUMS parsing and digesting."""

    def test_parses_asset_hash(self) -> None:
        text = "abc123  other.tar.gz\nDEF456  *obscura-x86_64-linux-stealth.tar.gz\n"
        assert _parse_checksum(text, "obscura-x86_64-linux-stealth.tar.gz") == "def456"

    def test_missing_asset_returns_none(self) -> None:
        assert (
            _parse_checksum("abc  other.tar.gz\n", "obscura-x86_64-linux.tar.gz")
            is None
        )

    def test_sha256_matches_hashlib(self, tmp_path: Path) -> None:
        path = tmp_path / "payload.bin"
        path.write_bytes(b"obscura")
        assert _sha256(path) == (
            "61d4945b6a7f3916c5fdaca44848cf918e2b376ebb78e5feb945a8c0c7a3bcd6"
        )


class TestExtractBinary:
    """Only the exact binary member is extracted."""

    def test_extracts_and_marks_executable(self, tmp_path: Path) -> None:
        archive = tmp_path / "obscura.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            payload = b"#!/bin/sh\n"
            info = tarfile.TarInfo("obscura")
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))

        dest = tmp_path / "installed"
        _extract_binary(archive, dest)

        assert dest.read_bytes() == payload
        assert dest.stat().st_mode & 0o111

    def test_missing_binary_member_raises(self, tmp_path: Path) -> None:
        archive = tmp_path / "obscura.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            info = tarfile.TarInfo("obscura-worker")
            info.size = 0
            tar.addfile(info, io.BytesIO(b""))

        with pytest.raises(RuntimeError, match="does not contain"):
            _extract_binary(archive, tmp_path / "installed")


class TestDownloadOrchestration:
    """``download_obscura`` tag building, checksum enforcement, cleanup."""

    def _stub_pipeline(
        self,
        monkeypatch: pytest.MonkeyPatch,
        calls: dict[str, str],
        *,
        computed_digest: str = GOOD_DIGEST,
    ) -> None:
        def fake_fetch(url: str, asset: str) -> str:
            calls["checksum_url"] = url
            return GOOD_DIGEST

        def fake_download(url: str, dest: Path) -> None:
            calls["download_url"] = url
            dest.write_bytes(b"payload")

        def fake_extract(archive: Path, binary: Path) -> None:
            calls["binary"] = str(binary)
            binary.write_bytes(b"bin")

        monkeypatch.setattr(
            "aria.scripts.obscura._get_platform_asset_name", lambda: ASSET
        )
        monkeypatch.setattr("aria.scripts.obscura._fetch_checksum", fake_fetch)
        monkeypatch.setattr("aria.scripts.obscura._download_file", fake_download)
        monkeypatch.setattr(
            "aria.scripts.obscura._sha256", lambda _path: computed_digest
        )
        monkeypatch.setattr("aria.scripts.obscura._extract_binary", fake_extract)

    @pytest.mark.parametrize(
        ("version", "expected_tag"),
        [("0.2.8", "v0.2.8"), ("v0.2.8", "v0.2.8"), ("nightly", "nightly")],
    )
    def test_version_tag_building(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        version: str,
        expected_tag: str,
    ) -> None:
        calls: dict[str, str] = {}
        self._stub_pipeline(monkeypatch, calls)

        result = download_obscura(tmp_path, version=version)

        assert result == tmp_path / "obscura"
        assert calls["checksum_url"].endswith(f"/{expected_tag}/SHA256SUMS")
        assert calls["download_url"].endswith(f"/{expected_tag}/{ASSET}")
        assert not (tmp_path / f".{ASSET}.part").exists()

    def test_checksum_mismatch_raises_and_removes_partial_download(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        calls: dict[str, str] = {}
        self._stub_pipeline(monkeypatch, calls, computed_digest="b" * 64)

        with pytest.raises(RuntimeError, match="Checksum mismatch"):
            download_obscura(tmp_path, version="0.2.8")

        assert not (tmp_path / f".{ASSET}.part").exists()
        assert "binary" not in calls
