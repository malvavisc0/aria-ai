"""Server manager for controlling the Aria API service lifecycle.

This module provides the ServerManager class for starting, stopping,
and monitoring the headless FastAPI service process.
"""

import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from urllib.error import URLError
from urllib.request import urlopen

from loguru import logger

from aria.config.folders import Data as DataConfig
from aria.config.folders import Debug as DebugConfig
from aria.config.service import Server
from aria.server.process_utils import (
    clear_state,
    is_process_running,
    load_state,
    save_state,
    stop_process,
)


@dataclass
class ServerStatus:
    """Status information for the API service.

    Attributes:
        running: Whether the server process is alive.
        healthy: Whether the server is responding to HTTP requests on /health.
        pid: Process ID of the running server, or None if not running.
        host: The host address the server is bound to.
        port: The port number the server is listening on.
        started_at: Timestamp when the server was started, or None.
        latency_ms: Round-trip time of the last /health check in milliseconds,
            or None if the server is not healthy.
    """

    running: bool
    healthy: bool
    pid: int | None
    host: str
    port: int
    started_at: datetime | None
    latency_ms: float | None = None

    @property
    def uptime_seconds(self) -> float | None:
        """Calculate uptime in seconds.

        Returns:
            Uptime in seconds, or None if the server is not running.
        """
        if self.started_at is None:
            return None
        return (datetime.now() - self.started_at).total_seconds()


class ServerManager:
    """Manages the Aria API service lifecycle.

    This class provides methods to start, stop, restart, and monitor the
    headless FastAPI service. It handles both development (uv) and installed
    package (pip) environments.

    Process state is persisted to a JSON file, allowing the manager to track
    servers started by other processes (e.g., CLI to API).

    Args:
        host: Host address to bind the server to. Defaults to Server.host.
        port: Port number to listen on. Defaults to Server.port.

    Attributes:
        pid: Process ID of the running server, or None if not running.
        started_at: Timestamp when the server was started, or None.
        uptime: Uptime in seconds, or None if not running.

    Example:
        ```python
        manager = ServerManager()

        # Start in background
        manager.start()
        print(f"Server PID: {manager.pid}")

        # Check status
        status = manager.get_status()
        print(f"Running: {status.running}, Uptime: {status.uptime_seconds}s")

        # Stop the server
        manager.stop()
        ```
    """

    PID_FILE = DataConfig.path / "server.json"

    @staticmethod
    def get_startup_error() -> str | None:
        """Return a captured startup error summary, if available."""
        path = DebugConfig.startup_error_path
        if not path.is_file():
            return None

        try:
            content = path.read_text(encoding="utf-8").strip()
        except OSError:
            return None

        if not content:
            return None

        parsed: dict[str, str] = {}
        for line in content.splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                parsed[key.strip()] = value.strip()

        phase = parsed.get("phase")
        error = parsed.get("error")
        if phase and error:
            return f"{phase} startup failed: {error}"
        return content

    def __init__(self, host: str | None = None, port: int | None = None):
        """Initialize the ServerManager.

        Args:
            host: Host address to bind the server to. Defaults to the
                configured ``Server.host`` resolved at call time (so a
                ``reload_env`` is honored, unlike an import-time default).
            port: Port number to listen on. Defaults to ``Server.port``
                at call time.

        Loads any existing process state from the PID file.
        """
        self._host = host if host is not None else Server.host
        self._port = port if port is not None else Server.port
        self._process: subprocess.Popen | None = None
        self._started_at: datetime | None = None

        # Load existing state from PID file
        self._load_state()

    def _load_state(self) -> None:
        """Load process state from the PID file.

        If the PID file exists and the process is still running,
        restores the _pid and _started_at from the saved state.
        If the saved PID is no longer running, clears all state.
        """
        state = load_state(self.PID_FILE)
        pid = state.get("pid")
        started_at_str = state.get("started_at")

        if pid and is_process_running(pid):
            self._pid = pid
            if started_at_str and isinstance(started_at_str, str):
                self._started_at = datetime.fromisoformat(started_at_str)
        else:
            self._pid = None
            self._started_at = None

    def _save_state(self) -> None:
        """Save process state to the PID file."""
        data = {
            "pid": self.pid,
            "host": self._host,
            "port": self._port,
            "started_at": (self._started_at.isoformat() if self._started_at else None),
        }
        save_state(self.PID_FILE, data)

    def _clear_state(self) -> None:
        """Clear the PID file and reset all in-memory state."""
        self._pid = None
        self._process = None
        self._started_at = None
        clear_state(self.PID_FILE)

    @property
    def host(self) -> str:
        """The host address the server is bound to."""
        return self._host

    @property
    def port(self) -> int:
        """The port number the server is listening on."""
        return self._port

    @property
    def pid(self) -> int | None:
        """Get the process ID of the running server.

        Returns:
            Process ID, or None if the server is not running.
        """
        if self._process is not None:
            return self._process.pid
        return getattr(self, "_pid", None)

    @property
    def started_at(self) -> datetime | None:
        """Get the time when the server was started.

        Returns:
            Start timestamp, or None if the server is not running.
        """
        return self._started_at

    def _build_command(self) -> list[str]:
        """Build the uvicorn command for the headless API service."""
        return [
            sys.executable,
            "-m",
            "uvicorn",
            "aria.api.server:app",
            "--host",
            self._host or "0.0.0.0",
            "--port",
            str(self._port),
        ]

    def _resolve_cwd(self) -> str:
        """Return ARIA_HOME as the CWD for the API subprocess."""
        return str(DataConfig.path)

    def start(self) -> bool:
        """Start the webserver as a background subprocess.

        Stdout and stderr are appended to the application log file so that
        API output is visible in the Logs tab and pipe-buffer deadlocks
        are avoided (a PIPE that is never read will block the child process
        once the OS buffer fills up).

        The log file handle is opened without ``with`` so it remains open
        for the lifetime of the subprocess (the OS will close it when the
        child exits).

        Returns:
            True if the server was started successfully,
            False if the server is already running.
        """
        if self.is_running():
            return False

        from aria.config.folders import Debug as DebugConfig

        log_path = DebugConfig.logs_path
        log_path.parent.mkdir(parents=True, exist_ok=True)

        aria_home = self._resolve_cwd()
        os.chdir(aria_home)

        cmd = self._build_command()
        log_file = open(log_path, "a")
        from aria.config.folders import get_augmented_env

        env = get_augmented_env()
        env["DEBUG"] = "false"
        self._process = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=log_file,
            env=env,
            cwd=aria_home,
        )
        log_file.close()  # safe: the OS dup'd the fd into the child process
        self._started_at = datetime.now()
        self._save_state()
        return True

    def run(self) -> None:
        """Run the webserver in the foreground (blocking).

        This method blocks until the server is stopped (Ctrl+C).
        Does nothing if the server is already running.

        The child is spawned with ``Popen`` (not ``subprocess.run``) so the
        live PID is persisted in ``server.json`` for the whole foreground
        session — ``aria server status``/``stop`` then see it from other
        processes instead of reporting it stopped.
        """
        if self.is_running():
            return

        aria_home = self._resolve_cwd()
        os.chdir(aria_home)

        cmd = self._build_command()
        log_path = DebugConfig.logs_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(log_path, "a")  # noqa: WPS515 — kept open for subprocess lifetime
        try:
            from aria.config.folders import get_augmented_env

            env = get_augmented_env()
            env["DEBUG"] = "false"
            self._process = subprocess.Popen(
                cmd,
                env=env,
                stdout=log_file,
                stderr=log_file,
                cwd=aria_home,
            )
            self._started_at = datetime.now()
            self._save_state()
            return_code = self._process.wait()
            if return_code != 0:
                startup_error = self.get_startup_error()
                if startup_error:
                    raise RuntimeError(startup_error)
                raise RuntimeError(f"Web UI exited with status {return_code}")
        finally:
            log_file.close()
            self._process = None
            self._clear_state()

    def stop(self, timeout: float = 10.0) -> bool:
        """Stop the running webserver.

        Sends SIGTERM to the process, then SIGKILL if it doesn't
        terminate within the timeout period.

        Args:
            timeout: Maximum seconds to wait for graceful shutdown.

        Returns:
            True if the server was stopped successfully, False if it was
            not running — or did not die, in which case the PID file is
            kept so the stop can be retried.
        """
        if not self.is_running():
            return False

        pid = self.pid
        if pid is None:
            return False

        # If we have a Popen object, use it
        if self._process is not None:
            self._process.terminate()
            try:
                self._process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        else:
            # Otherwise, kill by PID using shared utility
            if not stop_process(pid, timeout):
                if is_process_running(pid):
                    logger.error(
                        f"Server PID {pid} survived SIGTERM+SIGKILL; "
                        "state kept for a retry"
                    )
                    return False

        self._clear_state()
        return True

    def is_running(self) -> bool:
        """Check if the server process is alive.

        Returns:
            True if the server process is alive, False otherwise.
        """
        # Check if we have an active Popen object
        if self._process is not None:
            return self._process.poll() is None

        # Check if there's a running process from the PID file
        pid = getattr(self, "_pid", None)
        if pid is not None:
            return is_process_running(pid)

        return False

    def _check_health(self) -> tuple[bool, float | None]:
        """Check health and measure round-trip latency.

        Returns:
            A tuple of (healthy, latency_ms). ``latency_ms`` is the
            round-trip time in milliseconds, or None if the check failed.
        """
        import time

        try:
            host = self._host or "127.0.0.1"
            url = f"http://{host}:{self._port}/health"
            start = time.monotonic()
            with urlopen(url, timeout=1) as resp:
                elapsed_ms = (time.monotonic() - start) * 1000
                return resp.status == 200, elapsed_ms
        except (URLError, OSError):
            return False, None

    def get_status(self) -> ServerStatus:
        """Get detailed server status.

        Also clears stale in-memory state if the process has died
        unexpectedly (i.e. without an explicit ``stop()`` call), so that
        uptime and PID labels reset correctly in the API status output.

        Returns:
            ServerStatus dataclass with current server information.
        """
        running = self.is_running()
        if not running and (self._process is not None or self._started_at is not None):
            # Process died on its own — clear stale state so labels reset
            self._clear_state()

        healthy, latency_ms = self._check_health() if running else (False, None)
        return ServerStatus(
            running=running,
            healthy=healthy,
            pid=self.pid,
            host=self._host,
            port=self._port,
            started_at=self._started_at,
            latency_ms=latency_ms,
        )
