"""Tests for [`aria.server.voice`](../voice.py) managers."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from aria.server import voice as voice_mod
from aria.server.voice import (
    KokoroManager,
    ParakeetManager,
    PiperManager,
    WhisperCppManager,
)

pytestmark = pytest.mark.voice


class _FakeAsyncClient:
    """Minimal double for httpx.AsyncClient used by transcribe()/synthesize()."""

    def __init__(
        self,
        payload: dict | None = None,
        status: int = 200,
        content: bytes = b"",
    ) -> None:
        self._payload = payload or {"text": "hello world"}
        self._status = status
        self._content = content
        self.post = AsyncMock(
            return_value=MagicMock(
                status_code=self._status,
                content=self._content,
                raise_for_status=MagicMock(),
                json=lambda: self._payload,
            )
        )
        self.aclose = AsyncMock()


class TestWhisperCppManager:
    def _manager(self) -> WhisperCppManager:
        return WhisperCppManager(
            binary_path=Path("/bin/whisper-server"),
            model_path=Path("/models/ggml-small.en.bin"),
            port=9091,
            threads=32,
        )

    @pytest.mark.asyncio
    async def test_transcribe_posts_wav_to_inference(self) -> None:
        mgr = self._manager()
        fake = _FakeAsyncClient()
        setattr(mgr, "_client", fake)
        result = await mgr.transcribe(b"\x00\x01")
        assert result == "hello world"
        args, kwargs = fake.post.call_args
        assert args[0] == "http://127.0.0.1:9091/inference"
        assert kwargs["files"]["file"][0] == "audio.wav"
        assert kwargs["data"] == {"response_format": "json"}

    @pytest.mark.asyncio
    async def test_transcribe_returns_empty_when_not_running(self) -> None:
        mgr = self._manager()
        assert await mgr.transcribe(b"\x00\x01") == ""

    @pytest.mark.asyncio
    async def test_transcribe_returns_empty_on_http_error(self) -> None:
        mgr = self._manager()
        fake = _FakeAsyncClient()
        fake.post.side_effect = httpx.ConnectError("boom")
        setattr(mgr, "_client", fake)
        assert await mgr.transcribe(b"\x00\x01") == ""

    @pytest.mark.asyncio
    async def test_start_builds_correct_command(self) -> None:
        mgr = self._manager()
        with (
            patch.object(voice_mod.subprocess, "Popen") as mock_popen,
            patch.object(mgr, "_wait_for_health", AsyncMock(return_value=True)),
            patch.object(
                voice_mod.httpx, "AsyncClient", return_value=_FakeAsyncClient()
            ),
            patch.object(voice_mod.logger, "info"),
            patch.object(voice_mod, "_preflight_port"),
            patch("builtins.open", MagicMock()),
        ):
            assert await mgr.start() is True
        cmd = mock_popen.call_args[0][0]
        assert cmd == [
            "/bin/whisper-server",
            "--host",
            "127.0.0.1",
            "--port",
            "9091",
            "--model",
            "/models/ggml-small.en.bin",
            "-fa",
            "-t",
            "32",
        ]

    @pytest.mark.asyncio
    async def test_start_fails_and_cleans_up_when_unhealthy(self) -> None:
        mgr = self._manager()
        with (
            patch.object(voice_mod.subprocess, "Popen") as mock_popen,
            patch.object(mgr, "_wait_for_health", AsyncMock(return_value=False)),
            patch.object(mgr, "_cleanup_process") as mock_cleanup,
            patch.object(voice_mod.logger, "error"),
            patch.object(voice_mod, "_preflight_port"),
            patch("builtins.open", MagicMock()),
        ):
            assert await mgr.start() is False
        mock_popen.assert_called_once()
        mock_cleanup.assert_called_once()

    @pytest.mark.asyncio
    async def test_stop_closes_client(self) -> None:
        mgr = self._manager()
        fake = _FakeAsyncClient()
        setattr(mgr, "_client", fake)
        mgr._process = MagicMock()
        await mgr.stop()
        fake.aclose.assert_awaited_once()
        assert mgr._client is None

    def test_cleanup_process_kills_group(self) -> None:
        mgr = self._manager()
        proc = MagicMock(spec=subprocess.Popen)
        proc.pid = 12345
        mgr._process = proc
        with (
            patch("aria.server.voice.os.getpgid", return_value=12345),
            patch("aria.server.voice.os.killpg") as mock_killpg,
        ):
            mgr._cleanup_process()
        mock_killpg.assert_called_once()
        assert mgr._process is None


class TestParakeetManager:
    def _manager(self, tmp_path: Path) -> ParakeetManager:
        binary = tmp_path / "parakeet-cli"
        model = tmp_path / "ggml-parakeet.bin"
        binary.touch()
        model.touch()
        return ParakeetManager(binary, model, threads=32)

    @pytest.mark.asyncio
    async def test_start_requires_binary_and_model(self, tmp_path: Path) -> None:
        mgr = self._manager(tmp_path)
        assert await mgr.start() is True
        await mgr.stop()

    @pytest.mark.asyncio
    async def test_start_fails_when_model_missing(self, tmp_path: Path) -> None:
        binary = tmp_path / "parakeet-cli"
        binary.touch()
        mgr = ParakeetManager(binary, tmp_path / "missing.bin", threads=32)
        assert await mgr.start() is False

    @pytest.mark.asyncio
    async def test_transcribe_invokes_cli_and_joins_lines(self, tmp_path: Path) -> None:
        mgr = self._manager(tmp_path)
        await mgr.start()
        proc = MagicMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(b"hello\nworld\n", b""))
        create = AsyncMock(return_value=proc)
        with patch.object(voice_mod.asyncio, "create_subprocess_exec", create):
            result = await mgr.transcribe(b"RIFFwav")
        assert result == "hello world"
        cmd = create.call_args.args
        assert cmd[0].endswith("parakeet-cli")
        assert "-m" in cmd and "-f" in cmd
        assert "-t" in cmd and cmd[cmd.index("-t") + 1] == "32"
        assert "-np" in cmd
        # GPU stays enabled (matching whisper-server): -ng would disable it.
        assert "-ng" not in cmd

    @pytest.mark.asyncio
    async def test_transcribe_empty_and_unready_return_empty(
        self, tmp_path: Path
    ) -> None:
        mgr = self._manager(tmp_path)
        assert await mgr.transcribe(b"RIFFwav") == ""
        await mgr.start()
        assert await mgr.transcribe(b"") == ""


class TestPiperManager:
    def _manager(self, tmp_path: Path) -> PiperManager:
        python = tmp_path / "python"
        model = tmp_path / "en_US-lessac-medium.onnx"
        config = tmp_path / "en_US-lessac-medium.onnx.json"
        for path in (python, model, config):
            path.touch()
        return PiperManager(python, model, config)

    @pytest.mark.asyncio
    async def test_start_requires_tool_and_voice(self, tmp_path: Path) -> None:
        mgr = self._manager(tmp_path)
        assert await mgr.start() is True
        await mgr.stop()

    @pytest.mark.asyncio
    async def test_start_fails_without_python(self, tmp_path: Path) -> None:
        model = tmp_path / "voice.onnx"
        config = tmp_path / "voice.onnx.json"
        model.touch()
        config.touch()
        mgr = PiperManager(tmp_path / "missing-python", model, config)
        assert await mgr.start() is False

    @pytest.mark.asyncio
    async def test_synthesize_runs_piper_and_returns_wav(self, tmp_path: Path) -> None:
        mgr = self._manager(tmp_path)
        await mgr.start()
        proc = MagicMock()
        proc.returncode = 0
        captured: list[str] = []

        async def fake_exec(*cmd: str, **_: object) -> MagicMock:
            captured.extend(cmd)
            Path(cmd[cmd.index("-f") + 1]).write_bytes(b"RIFFwav")
            proc.communicate = AsyncMock(return_value=(b"", b""))
            return proc

        create = AsyncMock(side_effect=fake_exec)
        with patch.object(voice_mod.asyncio, "create_subprocess_exec", create):
            result = await mgr.synthesize("Hello")
        assert result == b"RIFFwav"
        assert captured[1:4] == ["-m", "piper_tts", "-m"]
        assert "-c" in captured and "-f" in captured
        assert proc.communicate.await_args.kwargs["input"] == b"Hello"

    @pytest.mark.asyncio
    async def test_synthesize_blank_returns_empty(self, tmp_path: Path) -> None:
        mgr = self._manager(tmp_path)
        await mgr.start()
        assert await mgr.synthesize("   ") == b""


class TestKokoroManager:
    def _manager(self) -> KokoroManager:
        return KokoroManager(
            server_script=Path("/app/scripts/kokoro_server.py"),
            model_path=Path("/models/kokoro/kokoro-v1.0.onnx"),
            voices_path=Path("/models/kokoro/voices-v1.0.bin"),
            python_exe=Path("/kokoro/bin/python"),
            port=9092,
            voice="af_heart",
            lang="en-us",
        )

    @pytest.mark.asyncio
    async def test_start_fails_when_python_missing(self, tmp_path: Path) -> None:
        mgr = KokoroManager(
            server_script=Path("/app/scripts/kokoro_server.py"),
            model_path=Path("/models/kokoro/kokoro-v1.0.onnx"),
            voices_path=Path("/models/kokoro/voices-v1.0.bin"),
            python_exe=tmp_path / "nonexistent-python",
            port=9092,
            voice="af_heart",
            lang="en-us",
        )
        assert await mgr.start() is False

    @pytest.mark.asyncio
    async def test_synthesize_posts_json_to_synthesize(self) -> None:
        mgr = self._manager()
        fake = _FakeAsyncClient(content=b"RIFFwav")
        setattr(mgr, "_client", fake)
        result = await mgr.synthesize("Hello")
        assert result == b"RIFFwav"
        args, kwargs = fake.post.call_args
        assert args[0] == "http://127.0.0.1:9092/synthesize"
        assert kwargs["json"] == {
            "text": "Hello",
            "voice": "af_heart",
            "lang": "en-us",
            "speed": 1.0,
        }

    @pytest.mark.asyncio
    async def test_synthesize_blank_text_returns_empty(self) -> None:
        mgr = self._manager()
        assert await mgr.synthesize("   ") == b""

    @pytest.mark.asyncio
    async def test_synthesize_returns_empty_when_not_running(self) -> None:
        mgr = self._manager()
        assert await mgr.synthesize("Hello") == b""

    @pytest.mark.asyncio
    async def test_synthesize_returns_empty_on_http_error(self) -> None:
        mgr = self._manager()
        fake = _FakeAsyncClient()
        fake.post.side_effect = httpx.ConnectError("boom")
        setattr(mgr, "_client", fake)
        assert await mgr.synthesize("Hello") == b""

    @pytest.mark.asyncio
    async def test_start_builds_correct_command(self) -> None:
        mgr = self._manager()
        with (
            patch.object(voice_mod.subprocess, "Popen") as mock_popen,
            patch.object(mgr, "_wait_for_health", AsyncMock(return_value=True)),
            patch.object(
                voice_mod.httpx, "AsyncClient", return_value=_FakeAsyncClient()
            ),
            patch.object(voice_mod.logger, "info"),
            patch.object(Path, "exists", return_value=True),
            patch.object(voice_mod, "_preflight_port"),
            patch("builtins.open", MagicMock()),
        ):
            assert await mgr.start() is True
        cmd = mock_popen.call_args[0][0]
        assert cmd == [
            "/kokoro/bin/python",
            "/app/scripts/kokoro_server.py",
            "--host",
            "127.0.0.1",
            "--port",
            "9092",
            "--model",
            "/models/kokoro/kokoro-v1.0.onnx",
            "--voices",
            "/models/kokoro/voices-v1.0.bin",
        ]

    @pytest.mark.asyncio
    async def test_start_fails_and_cleans_up_when_unhealthy(self) -> None:
        mgr = self._manager()
        with (
            patch.object(voice_mod.subprocess, "Popen") as mock_popen,
            patch.object(mgr, "_wait_for_health", AsyncMock(return_value=False)),
            patch.object(mgr, "_cleanup_process") as mock_cleanup,
            patch.object(voice_mod.logger, "error"),
            patch.object(Path, "exists", return_value=True),
            patch.object(voice_mod, "_preflight_port"),
            patch("builtins.open", MagicMock()),
        ):
            assert await mgr.start() is False
        mock_popen.assert_called_once()
        mock_cleanup.assert_called_once()

    @pytest.mark.asyncio
    async def test_stop_closes_client(self) -> None:
        mgr = self._manager()
        fake = _FakeAsyncClient()
        setattr(mgr, "_client", fake)
        mgr._process = MagicMock()
        await mgr.stop()
        fake.aclose.assert_awaited_once()
        assert mgr._client is None


class TestPortPreflight:
    """Tests for _preflight_port and pids_on_port helpers."""

    def test_returns_immediately_when_port_free(self) -> None:
        with patch.object(voice_mod, "_port_in_use", return_value=False):
            _preflight_port = voice_mod._preflight_port
            _preflight_port(9999, "test")  # should not raise

    def test_kills_stale_process_on_port(self) -> None:
        with (
            patch.object(voice_mod, "_port_in_use", side_effect=[True, False, False]),
            patch.object(voice_mod, "pids_on_port", return_value=[12345]),
            patch("aria.server.voice.os.kill") as mock_kill,
            patch("aria.server.voice.time.sleep"),
        ):
            voice_mod._preflight_port(9091, "whisper.cpp")
            mock_kill.assert_called_once_with(12345, voice_mod.signal.SIGTERM)

    def test_raises_when_port_still_in_use_after_kill(self) -> None:
        with (
            patch.object(voice_mod, "_port_in_use", return_value=True),
            patch.object(voice_mod, "pids_on_port", return_value=[12345]),
            patch("aria.server.voice.os.kill"),
            patch("aria.server.voice.time.sleep"),
            pytest.raises(RuntimeError, match="still in use"),
        ):
            voice_mod._preflight_port(9091, "whisper.cpp")

    def test_raises_when_no_pids_found(self) -> None:
        with (
            patch.object(voice_mod, "_port_in_use", return_value=True),
            patch.object(voice_mod, "pids_on_port", return_value=[]),
            pytest.raises(RuntimeError, match="unknown process"),
        ):
            voice_mod._preflight_port(9091, "whisper.cpp")
