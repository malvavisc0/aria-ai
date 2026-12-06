"""Tests for [`aria.config.api.Voice`](../api.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from aria.config.api import Voice

pytestmark = pytest.mark.voice


class TestVoice:
    def test_not_available_without_binary(self, tmp_path: Path) -> None:
        import aria.config.folders as folders_mod

        with _patch_paths(folders_mod, tmp_path):
            assert Voice.is_available() is False

    def test_disabled_overrides_installed_binary(self, tmp_path: Path) -> None:
        """ARIA_VOICE_ENABLED=false disables voice even when the binary exists."""
        import aria.config.folders as folders_mod

        with _patch_paths(folders_mod, tmp_path):
            exe = tmp_path / "bin" / "whisper-server"
            exe.parent.mkdir(parents=True, exist_ok=True)
            exe.touch()
            original = Voice.enabled
            try:
                Voice.enabled = False
                assert Voice.is_available() is False
            finally:
                Voice.enabled = original

    def test_available_with_binary(self, tmp_path: Path) -> None:
        import aria.config.folders as folders_mod

        with _patch_paths(folders_mod, tmp_path):
            exe = tmp_path / "bin" / "whisper-server"
            exe.parent.mkdir(parents=True, exist_ok=True)
            exe.touch()
            original = Voice.enabled
            try:
                Voice.enabled = True
                assert Voice.is_available() is True
                assert Voice.get_whisper_binary_path() == exe
            finally:
                Voice.enabled = original

    def test_nested_release_dir_is_not_accepted(self, tmp_path: Path) -> None:
        """A nested leftover (un-flattened install) is a broken install:
        reported missing so preflight/init surface it, never silently
        accepted as the flat-layout contract requires."""
        import aria.config.folders as folders_mod

        with _patch_paths(folders_mod, tmp_path):
            exe = tmp_path / "bin" / "whisper-bin-ubuntu-x64" / "whisper-server"
            exe.parent.mkdir(parents=True)
            exe.touch()
            original = Voice.enabled
            try:
                Voice.enabled = True
                assert Voice.is_available() is False
            finally:
                Voice.enabled = original
            assert Voice.get_whisper_binary_path() is None

    def test_kokoro_availability(self, tmp_path: Path) -> None:
        import aria.config.folders as folders_mod

        with _patch_paths(folders_mod, tmp_path):
            model = Voice.get_kokoro_model_path()
            model.parent.mkdir(parents=True)
            assert Voice.is_kokoro_available() is False
            model.touch()
            assert Voice.is_kokoro_available() is True

    def test_auto_stt_prefers_parakeet_when_installed(self, tmp_path: Path) -> None:
        import aria.config.folders as folders_mod

        with _patch_paths(folders_mod, tmp_path):
            (tmp_path / "bin" / "parakeet-cli").touch()
            Voice.get_parakeet_model_path().parent.mkdir(parents=True, exist_ok=True)
            Voice.get_parakeet_model_path().touch()
            original_backend = Voice.stt_backend
            original_enabled = Voice.enabled
            try:
                Voice.stt_backend = "auto"
                Voice.enabled = True
                assert Voice.resolve_stt_backend() == "parakeet"
                assert Voice.is_available() is True
            finally:
                Voice.stt_backend = original_backend
                Voice.enabled = original_enabled

    def test_explicit_whisper_backend_ignores_parakeet(self, tmp_path: Path) -> None:
        import aria.config.folders as folders_mod

        with _patch_paths(folders_mod, tmp_path):
            (tmp_path / "bin" / "parakeet-cli").touch()
            (tmp_path / "bin" / "whisper-server").touch()
            original = Voice.stt_backend
            try:
                Voice.stt_backend = "whisper-server"
                assert Voice.resolve_stt_backend() == "whisper-server"
            finally:
                Voice.stt_backend = original

    def test_piper_voice_paths(self, tmp_path: Path) -> None:
        import aria.config.folders as folders_mod

        with _patch_paths(folders_mod, tmp_path):
            model = Voice.get_piper_model_path()
            config = Voice.get_piper_config_path()
            assert model.parent.name == "piper"
            assert config == model.with_suffix(".onnx.json")

    def test_piper_engine_resolution(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import aria.config.folders as folders_mod

        with _patch_paths(folders_mod, tmp_path):
            model = Voice.get_piper_model_path()
            model.parent.mkdir(parents=True, exist_ok=True)
            model.touch()
            Voice.get_piper_config_path().touch()
            python = tmp_path / "piper-python"
            python.touch()
            monkeypatch.setattr(
                Voice,
                "get_piper_python",
                classmethod(lambda cls: python),
            )
            original = Voice.tts_engine
            try:
                Voice.tts_engine = "piper"
                assert Voice.resolve_tts_engine() == "piper"
            finally:
                Voice.tts_engine = original

    def test_whisper_model_path_uses_config_model(self, tmp_path: Path) -> None:
        import aria.config.folders as folders_mod

        with _patch_paths(folders_mod, tmp_path):
            assert Voice.get_whisper_model_path() == (
                tmp_path / "models" / f"ggml-{Voice.whisper_model}.bin"
            )


def _patch_paths(folders_mod, tmp_path: Path):
    """Point Bin.path/Models.path at a temp dir for configuration checks."""
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        old_bin = folders_mod.Bin.path
        old_models = folders_mod.Models.path
        (tmp_path / "bin").mkdir(parents=True, exist_ok=True)
        (tmp_path / "models").mkdir(parents=True, exist_ok=True)
        try:
            folders_mod.Bin.path = tmp_path / "bin"
            folders_mod.Models.path = tmp_path / "models"
            yield
        finally:
            folders_mod.Bin.path = old_bin
            folders_mod.Models.path = old_models

    return _ctx()
