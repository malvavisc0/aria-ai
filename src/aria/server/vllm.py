"""vLLM inference server manager.

Manages the vLLM chat process required by the Aria API:
  - Chat server (port 9090): ``python -m vllm.entrypoints.openai.api_server``

Process state is persisted to ``data/vllm_servers.json`` so the manager
can track servers started by other processes (e.g. CLI to API).

Example:
    ```python
    from aria.server.vllm import VllmServerManager

    manager = VllmServerManager()
    manager.start_all()   # starts chat, waits for /health
    # ... run the API ...
    manager.stop_all()    # graceful shutdown
    ```
"""

import os
import socket
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from loguru import logger

from aria.config.folders import Data as DataConfig
from aria.server.process_utils import (
    _group_alive,
    clear_state,
    is_process_running,
    load_state,
    pids_on_port,
    process_start_time,
    same_process_identity,
    save_state,
    stop_process_group,
)
from aria.server.vllm_command import _VllmCommandMixin


def _redact_command(cmd: list[str]) -> str:
    """Join a command for logging, masking secret flag values."""
    redacted = list(cmd)
    for index, arg in enumerate(redacted[:-1]):
        if arg == "--api-key":
            redacted[index + 1] = "***"
    return " ".join(redacted)


class VllmServerManager(_VllmCommandMixin):
    """Manages vLLM inference server processes for chat.

    All chat servers are launched as
    ``python -m vllm.entrypoints.openai.api_server`` with model-specific flags.

    Process state is persisted to ``data/vllm_servers.json`` so the manager
    can track servers started by other processes (e.g. CLI to API).

    Args:
        host: Host address for all servers.

    Example:
        ```python
        manager = VllmServerManager()
        manager.start_all()
        # ... run the API ...
        manager.stop_all()
        ```
    """

    PID_FILE = DataConfig.path / "vllm_servers.json"
    HEALTH_POLL_INTERVAL = 1.0
    HEALTH_TIMEOUT = 600  # vLLM cold start: compile + profiling + CUDA graphs

    def __init__(
        self,
        host: str = "0.0.0.0",
    ) -> None:
        self._host = host
        self._pids: dict[str, int] = {}
        self._pid_identity: dict[str, int] = {}
        self._load_valid_pids()

    def _load_valid_pids(self) -> None:
        """Load PIDs from state, keeping only verified processes.

        Each entry persists the kernel start time next to the PID: after
        a reboot (or PID reuse by an unrelated process) the stored PID may
        name a live process Aria never started, and signalling it would
        kill someone else's workload. A mismatched identity drops the
        entry; legacy entries without identity fall back to the running
        check.
        """
        state = load_state(self.PID_FILE)
        for role, entry in state.items():
            if not isinstance(entry, dict):
                # Legacy state format: bare PID without identity.
                if isinstance(entry, int) and is_process_running(entry):
                    self._pids[role] = entry
                    self._pid_identity[role] = process_start_time(entry) or -1
                continue
            pid = entry.get("pid")
            start_time = entry.get("start_time")
            if (
                isinstance(pid, int)
                and isinstance(start_time, int)
                and same_process_identity(pid, start_time)
            ):
                self._pids[role] = pid
                self._pid_identity[role] = start_time

    def _save_pids(self) -> None:
        """Save current PIDs to state file (PID + kernel start time)."""
        save_state(
            self.PID_FILE,
            {
                role: {"pid": pid, "start_time": self._pid_identity.get(role, -1)}
                for role, pid in self._pids.items()
            },
        )

    def _clear_pids(self) -> None:
        """Clear state file and reset in-memory PIDs."""
        self._pids.clear()
        self._pid_identity.clear()
        clear_state(self.PID_FILE)

    @staticmethod
    def _find_orphan_pids() -> list[int]:
        """Scan for running vLLM processes not tracked by the PID file.

        Uses ``pgrep`` to find processes matching the vLLM entrypoint
        command pattern. Returns the distinct process-group IDs owning
        those processes so that ``stop_process_group`` can kill the entire
        tree, including groups whose leader already exited.

        Returns:
            Sorted list of vLLM process-group IDs found on the system.
        """
        try:
            result = subprocess.run(
                ["pgrep", "-f", "vllm.entrypoints.openai.api_server"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode != 0 or not result.stdout.strip():
                return []
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
            return []

        pids = [int(p) for p in result.stdout.strip().split("\n") if p.strip()]
        if not pids:
            return []

        # Keep the PGID even when its leader is gone: surviving children
        # still belong to that group and killpg reaches them.
        leaders: set[int] = set()
        for pid in pids:
            try:
                leaders.add(os.getpgid(pid))
            except (OSError, ProcessLookupError):
                # Process vanished between pgrep and getpgid
                continue

        return sorted(leaders)

    @staticmethod
    def _port_in_use(port: int, host: str = "127.0.0.1") -> bool:
        """Return True if *port* already has a listener on *host*.

        Uses a raw TCP connect (no HTTP) so it detects any process bound
        to the port, not just a healthy vLLM server.
        """
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.5)
        try:
            return sock.connect_ex((host, port)) == 0
        finally:
            sock.close()

    def _preflight_port_check(self, port: int) -> None:
        """Detect and clean up stale vLLM processes before starting.

        When a previous aria instance was killed (not shut down gracefully),
        its vLLM child can survive as an orphan — holding VRAM and the
        target port.  Starting a new vLLM alongside produces a confusing
        ``OSError: Address already in use`` or, worse, a silently wrong
        GPU-memory clamp (low free VRAM → tiny context → history eviction).

        This check runs before any server config is computed:

        1. If the port is free, return immediately (the common case).
        2. If the port is occupied **by a vLLM orphan** we own, stop it
           automatically and log clearly.
        3. If the port is occupied by something else, abort with an
           actionable error so the user can stop it manually.

        Args:
            port: Target port for the new vLLM server.
        """
        if not self._port_in_use(port):
            return

        logger.warning(
            f"Port {port} is already in use — checking for stale vLLM processes..."
        )

        # Only vLLM groups that actually hold *port* are stale for this
        # start; killing every vLLM on the machine would terminate healthy
        # servers belonging to other aria instances.
        listeners = pids_on_port(port)
        listener_pgids: set[int] = set()
        for listener in listeners:
            try:
                listener_pgids.add(os.getpgid(listener))
            except (OSError, ProcessLookupError):
                continue
        stale_pids = [pid for pid in self._find_orphan_pids() if pid in listener_pgids]

        if not stale_pids:
            raise RuntimeError(
                f"Port {port} is already in use by a non-vLLM process. "
                f"Stop it manually before starting aria:\n"
                f"  lsof -ti :{port} | xargs kill"
            )

        logger.info(
            f"Found {len(stale_pids)} stale vLLM process group(s) on "
            f"port {port}: {stale_pids} — stopping them..."
        )
        for pid in stale_pids:
            stop_process_group(pid, timeout=10.0)

        # Give the OS a moment to release the port.
        time.sleep(1)

        if self._port_in_use(port):
            raise RuntimeError(
                f"Port {port} is still in use after stopping stale vLLM "
                f"processes. A non-vLLM process may be holding it.\n"
                f"  lsof -ti :{port} | xargs kill"
            )

        logger.info(f"Port {port} is now free after cleaning up stale vLLM.")

    def _wait_for_ready(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        proc: subprocess.Popen | None = None,
    ) -> bool:
        """Poll ``/health`` until the server returns HTTP 200 or timeout.

        Also checks if the process is still alive — if it exits before
        becoming healthy, returns False immediately.

        Args:
            host: Server host.
            port: Server port.
            timeout: Maximum seconds to wait (default: ``HEALTH_TIMEOUT``).
            proc: Optional subprocess to check for early exit.

        Returns:
            True if the server became ready, False if timed out or crashed.
        """
        if timeout is None:
            timeout = self.HEALTH_TIMEOUT

        url = f"http://{host}:{port}/health"
        deadline = time.time() + timeout

        while time.time() < deadline:
            # Check if process crashed
            if proc is not None and proc.poll() is not None:
                return False

            try:
                with urlopen(url, timeout=2) as resp:
                    if resp.status == 200:
                        return True
            except (URLError, OSError):
                pass
            time.sleep(self.HEALTH_POLL_INTERVAL)

        return False

    def start_all(self, force_restart: bool = False) -> None:
        """Start the chat vLLM server process.

        Args:
            force_restart: If True, stop any running vLLM servers before
                starting fresh. Useful for reloading with new config.

        Raises:
            RuntimeError: If the server fails to start or become ready.
        """
        if force_restart and self._pids:
            logger.info("Force restart requested — stopping existing vLLM servers")
            self.stop_all()
        from aria.config.api import Vllm as VllmConfig
        from aria.config.models import Chat
        from aria.scripts.vllm import is_vllm_installed

        if not VllmConfig.remote and not is_vllm_installed():
            raise RuntimeError("vLLM is not installed. Run: aria llm install")

        # Preflight runs before any GPU-memory/context-size computation so a
        # surviving orphan (holding VRAM + the port) doesn't silently produce
        # a tiny context clamp or an Address-already-in-use error.
        if not VllmConfig.remote:
            self._preflight_port_check(Chat.get_port())

        if not Chat.model_path:
            raise RuntimeError(
                "Chat model path is not configured. "
                "Set CHAT_MODEL_PATH in your .env file."
            )

        chat_cmd = self._prepare_chat_cmd()
        servers: list[tuple[str, list[str], int]] = [
            ("chat", chat_cmd, Chat.get_port())
        ]

        procs, log_files = self._launch_servers(servers)
        self._save_pids()
        try:
            self._await_ready(servers, procs, log_files)
        except RuntimeError:
            # Hybrid Mamba+attention models size a fixed Mamba state cache
            # per decode sequence; vLLM's default max_num_seqs (256) can
            # exceed the blocks that fit, which only surfaces after CUDA
            # graph capture. Retry once with max_num_seqs clamped to the
            # reported capacity rather than leaving the user to hit the
            # crash the config comment warns about.
            retry_cmd = self._mamba_clamped_cmd(chat_cmd, log_files.get("chat"))
            if retry_cmd is None:
                raise
            logger.warning(
                "Retrying chat server with max_num_seqs clamped to Mamba "
                "cache capacity."
            )
            servers = [("chat", retry_cmd, Chat.get_port())]
            procs, log_files = self._launch_servers(servers)
            self._save_pids()
            self._await_ready(servers, procs, log_files)
        logger.info("All vLLM server instances are ready.")

    def _launch_servers(
        self, servers: list[tuple[str, list[str], int]]
    ) -> tuple[dict[str, subprocess.Popen], dict[str, Path]]:
        """Spawn each server process, returning procs and log-file paths."""
        from aria.config.api import Vllm as VllmConfig
        from aria.config.folders import Debug as DebugConfig
        from aria.config.folders import get_augmented_env

        DebugConfig.path.mkdir(parents=True, exist_ok=True)
        procs: dict[str, subprocess.Popen] = {}
        log_files: dict[str, Path] = {}
        for role, cmd, port in servers:
            log_file = DebugConfig.logs_path.parent / "vllm.log"
            log_files[role] = log_file
            logger.info(
                f"Starting {role} server on port {port}: {_redact_command(cmd)}"
            )
            logger.info(f"  stderr → {log_file}")

            log_fh = open(log_file, "w")
            env = get_augmented_env()
            # Prepend the vLLM venv bin dir so JIT build tools (ninja, cc, …)
            # are discoverable by worker subprocesses spawned during
            # profiling/warmup. flashinfer's sampling kernel and Triton both
            # shell out to these tools at runtime.
            vllm_bin = VllmConfig.get_venv_path() / "bin"
            if vllm_bin.is_dir():
                env["PATH"] = f"{vllm_bin}{os.pathsep}{env['PATH']}"

            proc = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=env,
            )
            log_fh.close()
            self._pids[role] = proc.pid
            self._pid_identity[role] = process_start_time(proc.pid) or -1
            procs[role] = proc

            # If the process exits immediately it failed validation.
            time.sleep(3)
            if proc.poll() is not None:
                stderr_output = (
                    log_file.read_text().strip()[-2000:] if log_file.exists() else ""
                )
                raise RuntimeError(
                    f"vLLM server for '{role}' exited immediately "
                    f"(exit code {proc.returncode}). "
                    f"Log: {log_file}\n"
                    f"stderr: {stderr_output or '(none)'}"
                )
        return procs, log_files

    def _await_ready(
        self,
        servers: list[tuple[str, list[str], int]],
        procs: dict[str, subprocess.Popen],
        log_files: dict[str, Path],
    ) -> None:
        """Wait for every server to become ready; stop_all and raise on failure."""
        failed: list[str] = []
        for role, _, port in servers:
            logger.info(f"Waiting for {role} server on port {port}...")
            if self._wait_for_ready(self._host, port, proc=procs.get(role)):
                continue
            failed.append(role)
            log_tail = ""
            lf = log_files.get(role)
            if lf and lf.exists():
                log_tail = lf.read_text().strip()[-2000:]
            logger.error(
                f"{role} server failed to become ready on port {port}. "
                f"Log: {lf}\n"
                f"Last output: {log_tail or '(empty)'}"
            )

        if failed:
            self.stop_all()
            raise RuntimeError(
                f"The following servers failed to start: {', '.join(failed)}. "
                f"Check logs: {', '.join(str(log_files[f]) for f in failed)}"
            )

    def _stop_tracked_pids(self, timeout: float) -> tuple[set[int], dict[str, int]]:
        killed: set[int] = set()
        survivors: dict[str, int] = {}
        for role, pid in list(self._pids.items()):
            # Identity first: a reused PID names an unrelated process, and
            # signalling it would kill someone else's workload. Drop the
            # stale entry instead.
            if not same_process_identity(pid, self._pid_identity.get(role)):
                logger.warning(
                    f"{role} PID {pid} no longer matches the recorded process "
                    "identity — dropping stale state without signalling"
                )
                self._pids.pop(role, None)
                self._pid_identity.pop(role, None)
                continue
            # Group liveness, not leader liveness: a dead leader with live
            # children still owns VRAM and must be signalled via killpg.
            if not _group_alive(pid):
                continue
            logger.info(f"Stopping {role} server (PID/PGID {pid})...")
            stopped = stop_process_group(pid, timeout)
            if not stopped and _group_alive(pid):
                logger.warning(
                    f"{role} server (PID {pid}) did not stop — PID preserved for retry"
                )
                survivors[role] = pid
            else:
                killed.add(pid)
        return killed, survivors

    def _stop_orphans(
        self, orphans: list[int], killed: set[int], timeout: float
    ) -> tuple[set[int], set[int]]:
        new_survivors: set[int] = set()
        for pid in orphans:
            if pid in killed or not _group_alive(pid):
                continue
            stopped = stop_process_group(pid, timeout)
            if stopped or not _group_alive(pid):
                killed.add(pid)
            else:
                new_survivors.add(pid)
        return killed, new_survivors

    def stop_all(
        self, timeout: float = 10.0, skip_vllm: bool = False
    ) -> tuple[set[int], set[int]]:
        """Stop all running vLLM server processes.

        Sends SIGTERM to the process group, waits for graceful shutdown,
        then SIGKILL if needed. Falls back to scanning for orphaned vLLM
        processes when the PID file is stale or empty.

        Args:
            timeout: Maximum seconds to wait for graceful shutdown per process.
            skip_vllm: If True, clear PID tracking without killing the
                vLLM processes. The processes will keep running as orphans.
                Useful for rapid API restarts without model reload.

        Returns:
            ``(killed, survivors)`` PID sets so callers can report what
            actually happened instead of assuming success.
        """
        if skip_vllm:
            logger.info("Skipping vLLM shutdown — processes will keep running")
            self._clear_pids()
            return set(), set()

        killed_pids, tracked_survivors = self._stop_tracked_pids(timeout)
        # Survivor PIDs from both phases, as a plain set.
        survivors: set[int] = set(tracked_survivors.values())

        # Phase 2: scan for orphaned vLLM processes not in the PID file.
        # Scoped to this instance's port: a host-wide vLLM scan would kill
        # healthy servers belonging to other aria instances.
        # Lazy: config import kept off the module-load path.
        from aria.config.models import Chat

        listener_pgids: set[int] = set()
        for listener in pids_on_port(Chat.get_port()):
            try:
                listener_pgids.add(os.getpgid(listener))
            except (OSError, ProcessLookupError):
                continue
        orphans = [p for p in self._find_orphan_pids() if p not in killed_pids]
        orphans = [p for p in orphans if p in listener_pgids]
        if orphans:
            logger.info(
                f"Found {len(orphans)} orphaned vLLM process "
                f"group(s) on port {Chat.get_port()}: {orphans}"
            )
            killed_pids, orphan_survivors = self._stop_orphans(
                orphans, killed_pids, timeout
            )
            survivors.update(orphan_survivors)

        if survivors:
            # Preserve survivors in the PID file (keyed by role/orphan id)
            # so a retry can target them again.
            self._pids = {f"survivor-{pid}": pid for pid in survivors}
            self._save_pids()
            logger.warning(f"Some vLLM processes survived shutdown: {survivors}")
        else:
            self._clear_pids()
            logger.info("All vLLM server instances stopped.")
        return killed_pids, survivors
