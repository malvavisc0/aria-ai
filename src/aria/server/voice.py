"""Voice assistant managers for local STT and TTS backends.

STT can use ``ParakeetManager`` (one-shot parakeet-cli, the default when
installed) or ``WhisperCppManager`` (persistent whisper-server, the rollback
path). Both implement the same WAV-bytes-to-text contract. TTS can use the
persistent ``KokoroManager`` server or the one-shot ``PiperManager`` profile.

The persistent managers run a port preflight before spawning: if a stale
process from a crashed aria instance is still holding the port, it is killed
automatically so the new server can bind cleanly. stdout/stderr are redirected
to log files (``logs/whisper.log``, ``logs/kokoro.log``) so startup failures
are diagnosable without pipe-buffer deadlocks. Transcription/TTS subprocesses
only log failures and return empty audio/text, matching the existing contract.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import signal
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Callable, Protocol

import httpx
from loguru import logger

from aria.config.folders import Debug as DebugConfig
from aria.server.process_utils import pids_on_port, stop_port_listeners


def _port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """Return True if *port* already has a listener on *host."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.5)
    try:
        return sock.connect_ex((host, port)) == 0
    finally:
        sock.close()


# whisper.cpp emits bracketed/parenthesized non-speech annotations instead of
# text when a segment has no speech, e.g. "[BLANK_AUDIO]", "[SILENCE]",
# "(silence)", "[MUSIC]", "[NOISE]", "[ Silence ]". Strip these so leftover
# non-speech segments are treated as an empty transcription.
_NON_SPEECH_TAG_RE = re.compile(r"[\[(]\s*[A-Za-z _-]+\s*[\])]")


def strip_non_speech_tags(text: str) -> str:
    """Remove whisper.cpp non-speech bracket/paren tags, e.g. [BLANK_AUDIO]."""
    return _NON_SPEECH_TAG_RE.sub("", text).strip()


def stop_voice_servers(progress: Callable[[str], None] | None = None) -> None:
    """Stop whisper.cpp and kokoro by killing PIDs bound to their ports.

    External safety net mirroring the vLLM pattern in ``stop_server``. Both
    voice servers are detached (``start_new_session=True``), so they survive
    the web UI exiting — even when its own ``on_app_shutdown`` teardown is
    cut short (e.g. by the ``stop`` timeout). Kill anything still bound to
    the configured voice ports; it is a no-op when nothing is running.

    Args:
        progress: Optional callback for human-readable progress messages.
    """
    from aria.config.api import Voice

    for port, name in (
        (Voice.whisper_port, "whisper.cpp"),
        (Voice.kokoro_port, "kokoro TTS"),
    ):
        stop_port_listeners(port, name, progress=progress)


def _preflight_port(port: int, name: str) -> None:
    """Kill any stale process holding *port* before starting *name*.

    When a previous aria instance was killed (SIGKILL, OOM, crash), its
    voice child processes survive as orphans — holding the target port.
    Starting a new server alongside produces a confusing bind failure or,
    worse, the health check passes against the orphan while the new
    process silently dies.

    This check runs before spawning:

    1. If the port is free, return immediately (the common case).
    2. If the port is occupied, identify the PID(s) via ``lsof`` and
       kill them (SIGTERM → SIGKILL).
    3. If the port is still in use after killing, raise so the caller
       can log a clear error.
    """
    if not _port_in_use(port):
        return

    pids = pids_on_port(port)
    if not pids:
        raise RuntimeError(
            f"Port {port} is already in use by an unknown process. "
            f"Stop it manually before starting {name}:\n"
            f"  lsof -ti :{port} | xargs kill"
        )

    logger.warning(
        f"Port {port} is in use by PID(s) {pids} — "
        f"killing stale {name} process(es) before starting fresh..."
    )
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            continue

    time.sleep(1)

    if _port_in_use(port):
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                continue
        time.sleep(1)

    if _port_in_use(port):
        raise RuntimeError(
            f"Port {port} is still in use after killing stale {name} "
            f"process(es) (PID(s) {pids})."
        )

    logger.info(f"Port {port} is now free after cleaning up stale {name}.")


class STTManager(Protocol):
    """Speech-to-text backend contract used by the voice tool and lifecycle."""

    backend: str

    async def start(self) -> bool: ...

    async def transcribe(
        self, wav_bytes: bytes, timeout: float | None = None
    ) -> str: ...

    async def stop(self) -> None: ...


class TTSManager(Protocol):
    """Text-to-speech backend contract used by the lifecycle."""

    engine: str

    async def start(self) -> bool: ...

    async def synthesize(self, text: str) -> bytes: ...

    async def stop(self) -> None: ...


class _VoiceManagerHolder:
    stt: STTManager | None = None
    tts: TTSManager | None = None


_holder = _VoiceManagerHolder()


def get_stt_manager() -> STTManager | None:
    return _holder.stt


def set_stt_manager(m: STTManager | None) -> None:
    _holder.stt = m


def get_tts_manager() -> TTSManager | None:
    return _holder.tts


def set_tts_manager(m: TTSManager | None) -> None:
    _holder.tts = m


# Backwards-compatible names retained for callers that predate the backends.
def get_whisper_manager() -> STTManager | None:
    return get_stt_manager()


def set_whisper_manager(m: STTManager | None) -> None:
    set_stt_manager(m)


def get_kokoro_manager() -> TTSManager | None:
    return get_tts_manager()


def set_kokoro_manager(m: TTSManager | None) -> None:
    set_tts_manager(m)


class WhisperCppManager:
    """Manages a persistent whisper.cpp server (STT).

    ``backend`` identifies this implementation in capability/status output.

    Started during ``on_app_startup`` if ``Voice.is_available()``, stopped
    during ``on_app_shutdown``. The server is launched with
    ``whisper-server --host --port --model -fa -t N`` (no subcommand) and
    exposes a multipart ``/inference`` endpoint plus a ``/health`` probe.
    ``-fa`` enables flash attention (~13% faster, lower VRAM); ``-t`` sets
    the CPU thread count explicitly because whisper.cpp otherwise defaults
    to 4 threads even on much larger machines. GPU offload is automatic when
    the binary was built with a GPU backend (CUDA/Metal) — there is no
    runtime layer-offload flag (do not pass ``-ng``, which *disables* the
    GPU).
    """

    backend = "whisper-server"
    HEALTH_TIMEOUT = 30.0
    INFERENCE_PATH = "/inference"

    def __init__(
        self,
        binary_path: Path,
        model_path: Path,
        port: int,
        threads: int,
    ):
        self._binary = binary_path
        self._model = model_path
        self._port = port
        self._threads = max(1, threads)
        self._process: subprocess.Popen | None = None
        self._base_url = f"http://127.0.0.1:{port}"
        self._client: httpx.AsyncClient | None = None
        self._log_file: Path | None = None

    async def start(self) -> bool:
        """Start the whisper.cpp server and wait for it to become healthy."""
        try:
            _preflight_port(self._port, "whisper.cpp")
            cmd = [
                str(self._binary),
                "--host",
                "127.0.0.1",
                "--port",
                str(self._port),
                "--model",
                str(self._model),
                "-fa",
                "-t",
                str(self._threads),
            ]
            self._log_file = DebugConfig.logs_path.parent / "whisper.log"
            logger.debug(f"Starting whisper.cpp: {' '.join(cmd)}")
            logger.debug(f"  stderr → {self._log_file}")
            log_fh = open(self._log_file, "w")
            self._process = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            log_fh.close()
            if not await self._wait_for_health():
                logger.error("whisper.cpp /health did not become ready")
                self._cleanup_process()
                return False
            self._client = httpx.AsyncClient(timeout=60.0)
            logger.info(f"whisper.cpp started on port {self._port}")
            return True
        except Exception as e:
            logger.error(f"Failed to start whisper.cpp: {e}")
            await self.stop()
            return False

    async def transcribe(self, wav_bytes: bytes, timeout: float | None = None) -> str:
        """POST wav_bytes to /inference and return the transcript.

        ``timeout`` overrides the client's default request timeout; pass
        ``None`` to keep the default.
        """
        if self._client is None:
            return ""
        try:
            effective = timeout if timeout is not None else httpx.USE_CLIENT_DEFAULT
            response = await self._client.post(
                f"{self._base_url}{self.INFERENCE_PATH}",
                files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                data={"response_format": "json"},
                timeout=effective,
            )
            response.raise_for_status()
            return response.json().get("text", "")
        except httpx.HTTPError as e:
            logger.error(f"whisper.cpp transcription failed: {e}")
            return ""

    async def stop(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        self._cleanup_process()
        logger.info("whisper.cpp stopped")

    def _cleanup_process(self) -> None:
        if not isinstance(self._process, subprocess.Popen):
            self._process = None
            return
        try:
            os.killpg(os.getpgid(self._process.pid), signal.SIGTERM)
            self._process.wait(timeout=5)
        except (subprocess.TimeoutExpired, ProcessLookupError, OSError):
            with contextlib.suppress(Exception):
                self._process.kill()
                self._process.wait()
        self._process = None

    async def _wait_for_health(self) -> bool:
        """Poll the /health endpoint until it responds."""
        url = f"{self._base_url}/health"
        loop = asyncio.get_running_loop()
        start = loop.time()
        while loop.time() - start < self.HEALTH_TIMEOUT:
            if self._process is not None and self._process.poll() is not None:
                return False
            try:
                await loop.run_in_executor(
                    None, lambda: urllib.request.urlopen(url, timeout=2)
                )
                return True
            except Exception:
                pass
            await asyncio.sleep(0.3)
        return False


class ParakeetManager:
    """Run parakeet-cli once per transcription request (STT).

    The whisper.cpp prebuilt (v1.9.2+) ships ``parakeet-cli`` alongside
    ``whisper-server``; unlike whisper-server, Parakeet models are not served
    over HTTP. Each request writes the WAV to a temporary file and invokes the
    CLI with the configured CPU thread count. The model stays in the OS page
    cache between requests, and the measured process-only path is still faster
    than the old server round-trip.
    """

    backend = "parakeet"

    def __init__(
        self,
        binary_path: Path,
        model_path: Path,
        threads: int,
    ):
        self._binary = binary_path
        self._model = model_path
        self._threads = max(1, threads)
        self._ready = False

    async def start(self) -> bool:
        """Validate the binary/model pair; no persistent process is needed."""
        if not self._binary.is_file() or not self._model.is_file():
            logger.warning(
                "parakeet-cli or its model is missing — STT backend unavailable"
            )
            return False
        self._ready = True
        logger.info(f"parakeet-cli ready (threads={self._threads})")
        return True

    async def transcribe(self, wav_bytes: bytes, timeout: float | None = None) -> str:
        """Transcribe WAV bytes with one ``parakeet-cli`` invocation."""
        if not self._ready or not wav_bytes:
            return ""
        audio_path: Path | None = None
        proc: asyncio.subprocess.Process | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
                handle.write(wav_bytes)
                audio_path = Path(handle.name)
            cmd = [
                str(self._binary),
                "-m",
                str(self._model),
                "-f",
                str(audio_path),
                "-t",
                str(self._threads),
                "-np",
            ]
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=timeout or 60.0
            )
        except TimeoutError:
            if proc is not None:
                proc.kill()
                await proc.wait()
            logger.error("parakeet-cli transcription timed out")
            return ""
        except OSError as exc:
            logger.error(f"parakeet-cli failed to start: {exc}")
            return ""
        finally:
            if audio_path is not None:
                audio_path.unlink(missing_ok=True)
        if proc is None or proc.returncode != 0:
            details = stderr.decode("utf-8", errors="replace")[-500:]
            logger.error(f"parakeet-cli transcription failed: {details}")
            return ""
        output = stdout.decode("utf-8", errors="replace")
        return " ".join(line.strip() for line in output.splitlines() if line.strip())

    async def stop(self) -> None:
        self._ready = False


class PiperManager:
    """One-shot Piper TTS profile for low-power/latency-sensitive installs.

    Runs the isolated ``piper-tts`` tool through its interpreter. The model
    loads per synthesis (~0.3 s measured for lessac-medium), avoiding a
    persistent server and any GPL code in Aria's dependency tree.
    """

    engine = "piper"

    def __init__(
        self,
        python_exe: Path,
        model_path: Path,
        config_path: Path,
        timeout: float = 30.0,
    ):
        self._python = python_exe
        self._model = model_path
        self._config = config_path
        self._timeout = timeout
        self._ready = False

    async def start(self) -> bool:
        """Validate the tool interpreter and voice files."""
        if not self._python.is_file():
            logger.warning(
                f"piper-tts interpreter not found at {self._python} — TTS disabled"
            )
            return False
        if not self._model.is_file() or not self._config.is_file():
            logger.warning("Piper voice model/config is missing — TTS disabled")
            return False
        self._ready = True
        logger.info(f"Piper TTS ready ({self._model.stem})")
        return True

    async def synthesize(self, text: str) -> bytes:
        """Synthesize text to WAV bytes with one Piper invocation."""
        if not self._ready or not text.strip():
            return b""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            output_path = Path(handle.name)
        proc: asyncio.subprocess.Process | None = None
        stderr = b""
        try:
            cmd = [
                str(self._python),
                "-m",
                "piper_tts",
                "-m",
                str(self._model),
                "-c",
                str(self._config),
                "-f",
                str(output_path),
            ]
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await asyncio.wait_for(
                proc.communicate(input=text.encode("utf-8")), timeout=self._timeout
            )
            if proc.returncode != 0:
                details = stderr.decode("utf-8", errors="replace")[-500:]
                logger.error(f"piper synthesis failed: {details}")
                return b""
            return output_path.read_bytes()
        except TimeoutError:
            if proc is not None:
                proc.kill()
                await proc.wait()
            logger.error("piper synthesis timed out")
            return b""
        except OSError as exc:
            logger.error(f"piper failed to start: {exc}")
            return b""
        finally:
            output_path.unlink(missing_ok=True)

    async def stop(self) -> None:
        self._ready = False


class KokoroManager:
    """Manages a persistent Kokoro TTS HTTP server (one model load per session).

    Launches ``scripts/kokoro_server.py`` under the kokoro tool's Python so the
    ONNX model loads once at startup; subsequent ``synthesize()`` calls POST to
    ``/synthesize`` and return WAV bytes in ~300 ms (vs ~16 s per-subprocess
    reload of the one-shot CLI). Mirrors ``WhisperCppManager``: persistent
    subprocess + health poll + httpx client + graceful stop.
    """

    engine = "kokoro"
    HEALTH_TIMEOUT = 30.0
    SYNTHESIS_TIMEOUT = 30.0
    SYNTHESIZE_PATH = "/synthesize"

    def __init__(
        self,
        server_script: Path,
        model_path: Path,
        voices_path: Path,
        python_exe: Path,
        port: int,
        voice: str,
        lang: str,
    ):
        self._server_script = server_script
        self._model_path = model_path
        self._voices_path = voices_path
        self._python = python_exe
        self._port = port
        self._voice = voice
        self._lang = lang
        self._process: subprocess.Popen | None = None
        self._base_url = f"http://127.0.0.1:{port}"
        self._client: httpx.AsyncClient | None = None
        self._log_file: Path | None = None

    async def start(self) -> bool:
        """Start the kokoro server and wait for it to become healthy.

        Returns:
            True if the server started and passed the health probe, False
            otherwise (missing interpreter, load failure, or health timeout).
        """
        if not self._python.exists():
            logger.warning(
                f"kokoro Python interpreter not found at {self._python} — "
                "TTS disabled. Run 'aria voice download' to install kokoro-tts."
            )
            return False
        try:
            _preflight_port(self._port, "kokoro")
            cmd = [
                str(self._python),
                str(self._server_script),
                "--host",
                "127.0.0.1",
                "--port",
                str(self._port),
                "--model",
                str(self._model_path),
                "--voices",
                str(self._voices_path),
            ]
            self._log_file = DebugConfig.logs_path.parent / "kokoro.log"
            logger.debug(f"Starting kokoro server: {' '.join(cmd)}")
            logger.debug(f"  stderr → {self._log_file}")
            log_fh = open(self._log_file, "w")
            self._process = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            log_fh.close()
            if not await self._wait_for_health():
                logger.error("kokoro server /health did not become ready")
                self._cleanup_process()
                return False
            self._client = httpx.AsyncClient(timeout=self.SYNTHESIS_TIMEOUT)
            logger.info(f"kokoro TTS server started on port {self._port}")
            return True
        except Exception as e:
            logger.error(f"Failed to start kokoro server: {e}")
            await self.stop()
            return False

    async def synthesize(self, text: str) -> bytes:
        """POST text to /synthesize and return WAV bytes.

        Args:
            text: Text to synthesize.

        Returns:
            WAV bytes, or ``b""`` if synthesis fails or the server is down.
        """
        if self._client is None or not text.strip():
            return b""
        try:
            response = await self._client.post(
                f"{self._base_url}{self.SYNTHESIZE_PATH}",
                json={
                    "text": text,
                    "voice": self._voice,
                    "lang": self._lang,
                    "speed": 1.0,
                },
            )
            response.raise_for_status()
            return response.content
        except httpx.HTTPError as e:
            logger.error(f"kokoro synthesis failed: {e}")
            return b""

    async def stop(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        self._cleanup_process()
        logger.info("kokoro TTS server stopped")

    def _cleanup_process(self) -> None:
        if not isinstance(self._process, subprocess.Popen):
            self._process = None
            return
        try:
            os.killpg(os.getpgid(self._process.pid), signal.SIGTERM)
            self._process.wait(timeout=5)
        except (subprocess.TimeoutExpired, ProcessLookupError, OSError):
            with contextlib.suppress(Exception):
                self._process.kill()
                self._process.wait()
        self._process = None

    async def _wait_for_health(self) -> bool:
        """Poll the /health endpoint until it responds."""
        url = f"{self._base_url}/health"
        loop = asyncio.get_running_loop()
        start = loop.time()
        while loop.time() - start < self.HEALTH_TIMEOUT:
            if self._process is not None and self._process.poll() is not None:
                return False
            try:
                await loop.run_in_executor(
                    None, lambda: urllib.request.urlopen(url, timeout=2)
                )
                return True
            except Exception:
                pass
            await asyncio.sleep(0.3)
        return False
