"""Browser lifecycle management via Playwright CDP.

The BrowserManager owns the browser process: it starts during
on_app_startup() if the binary is available, stops during
on_app_shutdown(), and agents use browser tools without worrying about
lifecycle.

Example:
    ```python
    from aria.tools.browser.manager import (
        BrowserManager,
        set_browser_manager,
    )

    # During app startup
    manager = BrowserManager(binary_path, port=9222)
    if await manager.start():
        set_browser_manager(manager)

    # During app shutdown
    await manager.stop()
    set_browser_manager(None)
    ```
"""

from __future__ import annotations

import asyncio
import hashlib
import subprocess
import urllib.request
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import IO, cast

from loguru import logger
from playwright.async_api import (
    Browser,
    BrowserContext,
    Page,
    Playwright,
    Route,
    async_playwright,
)

from aria.config.folders import Debug
from aria.core.citations import _is_public_http
from aria.tools import tool_error_response, tool_success_response
from aria.tools._network_guard import HostUnreachableError, ensure_host_reachable
from aria.tools._output import cleanup_old_files
from aria.tools.browser.constants import (
    BROWSER_COMMAND_TIMEOUT,
    BROWSER_CONTENT_DIR,
    BROWSER_DEFAULT_PORT,
    DEFAULT_WAIT_STRATEGY,
    NAVIGATION_TIMEOUT,
)
from aria.tools.browser.content import get_text_content, is_navigation_failed
from aria.tools.browser.runtime import get_browser_manager, set_browser_manager
from aria.tools.errors import ToolError

__all__ = [
    "BrowserManager",
    "get_browser_manager",
    "set_browser_manager",
]


class BrowserError(ToolError):
    """Browser operation failure with agent-facing recovery guidance."""

    code = "BROWSER_ERROR"
    recoverable = True
    how_to_fix = "Use `ax web fetch` as a fallback, or retry the action."


def _build_content_filepath(url: str, action: str, suffix: str = ".txt") -> Path:
    """Build a stable, timestamped path for a persisted browser capture."""
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{timestamp}_{action}_{digest}{suffix}"
    return BROWSER_CONTENT_DIR / filename


class BrowserManager:
    """Manages browser lifecycle via CDP + Playwright.

    Started during on_app_startup(), stopped during on_app_shutdown().
    Agents use browser tools without worrying about lifecycle.

    The manager starts the browser in serve mode, which creates a CDP
    endpoint that Playwright connects to for browser automation.

    Attributes:
        _binary: Path to the browser binary.
        _port: CDP port for browser serve.
        _process: Subprocess running browser serve.
        _playwright: Playwright instance.
        _browser: Connected Browser instance.
        _context: Browser context with the SSRF request guard.
        _page: Current Page instance.
    """

    def __init__(
        self,
        binary_path: Path,
        port: int = BROWSER_DEFAULT_PORT,
        *,
        stealth: bool = True,
    ) -> None:
        """Initialize the browser manager.

        Args:
            binary_path: Path to the browser binary.
            port: CDP port for browser serve (default: 9222).
            stealth: Enable the browser's stealth mode.
        """
        self._binary = binary_path
        self._port = port
        self._stealth = stealth
        self._process: subprocess.Popen | None = None
        # Stderr of the browser process is redirected to a log file: an
        # undrained PIPE would block the browser once its OS buffer fills,
        # and the log keeps startup failures diagnosable.
        self._stderr_sink: IO[bytes] | None = None
        self._stderr_sink_path = Debug.path / "browser.log"
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        # Serialise all page operations — the browser serves a single page
        # and concurrent navigations destroy each other's execution context.
        self._page_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> bool:
        """Start browser serve and connect Playwright via CDP.

        This starts the browser process in serve mode, waits for
        the CDP endpoint to be ready, then connects Playwright.

        Returns:
            True if started successfully, False otherwise.
        """
        try:
            cmd = [
                str(self._binary),
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                str(self._port),
            ]
            if self._stealth:
                cmd.append("--stealth")
            logger.debug(f"Starting browser: {' '.join(cmd)}")

            def _spawn() -> subprocess.Popen:
                self._stderr_sink_path.parent.mkdir(parents=True, exist_ok=True)
                # stdout is discarded; stderr goes to the log file. Neither
                # pipe is ever drained, so a PIPE here would deadlock the
                # browser once its buffer fills.
                self._stderr_sink = open(self._stderr_sink_path, "ab")
                return subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=self._stderr_sink,
                )

            self._process = await asyncio.to_thread(_spawn)

            if not await self._wait_for_cdp():
                await asyncio.to_thread(self._cleanup_process)
                stderr = ""
                try:
                    stderr = (
                        await asyncio.to_thread(
                            self._stderr_sink_path.read_text, errors="replace"
                        )
                    )[-4096:]
                except OSError as exc:
                    logger.debug(f"Could not read browser stderr log: {exc}")
                detail = f": {stderr.strip()[-500:]}" if stderr.strip() else ""
                logger.error(f"Browser CDP endpoint did not become ready{detail}")
                return False

            self._playwright = await async_playwright().start()
            cdp_url = f"http://127.0.0.1:{self._port}"
            self._browser = await self._playwright.chromium.connect_over_cdp(cdp_url)

            # Browser workaround: ignore SSL errors
            context = await self._browser.new_context(ignore_https_errors=True)
            # Route every request (navigation, redirects, subresources)
            # through the SSRF guard; otherwise a public page could redirect
            # the browser to loopback or cloud metadata.
            await context.route("**/*", self._guard_request)
            self._context = context
            self._page = await context.new_page()

            logger.info(f"Browser started on port {self._port}")
            return True

        except Exception as e:
            logger.error(f"Failed to start browser: {e}")
            await self.stop()
            return False

    async def stop(self) -> None:
        """Close Playwright, terminate the browser process.

        Called from on_app_shutdown().
        """
        if self._browser:
            try:
                await self._browser.close()
            except Exception as e:
                logger.warning(f"Error closing browser: {e}")
            finally:
                self._browser = None

        if self._playwright:
            try:
                await self._playwright.stop()
            except Exception as e:
                logger.warning(f"Error stopping Playwright: {e}")
            finally:
                self._playwright = None

        # terminate/wait/kill are blocking; keep them off the event loop.
        await asyncio.to_thread(self._cleanup_process)
        self._context = None
        self._page = None
        logger.info("Browser stopped")

    def _cleanup_process(self) -> None:
        """Terminate the browser subprocess and close the stderr sink."""
        process = self._process
        self._process = None
        sink = self._stderr_sink
        self._stderr_sink = None
        if process is not None:
            try:
                process.terminate()
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            except Exception as e:
                logger.warning(f"Error terminating browser: {e}")
        if sink is not None:
            try:
                sink.close()
            except OSError as e:
                logger.debug(f"Error closing browser stderr sink: {e}")

    async def _wait_for_cdp(self, timeout: float = 15.0) -> bool:
        """Wait for the CDP endpoint to be ready.

        Polls the ``/json/version`` HTTP endpoint rather than just
        checking that the TCP port is open.  This avoids a race where
        the port is bound but the HTTP handler is not yet serving.

        Args:
            timeout: Maximum time to wait in seconds.

        Returns:
            True if CDP is ready, False if timeout.
        """
        url = f"http://127.0.0.1:{self._port}/json/version"
        loop = asyncio.get_running_loop()
        start_time = loop.time()

        def _probe() -> bool:
            with urllib.request.urlopen(url, timeout=2) as response:
                return response.status == 200

        while loop.time() - start_time < timeout:
            try:
                if await asyncio.to_thread(_probe):
                    logger.debug("CDP endpoint is ready")
                    return True
            except Exception as exc:
                logger.debug(f"CDP readiness probe failed: {exc}")
            await asyncio.sleep(0.3)

        return False

    # ------------------------------------------------------------------
    # Page state helpers
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        """Check if the browser is running."""
        return (
            self._process is not None
            and self._browser is not None
            and self._page is not None
        )

    async def _ensure_page(self) -> bool:
        """Ensure a valid page exists, restarting browser if needed.

        Returns:
            True if a valid page is available, False otherwise.
        """
        if self._is_page_valid():
            return True

        logger.warning("Browser page invalid, attempting to restart...")
        await self.stop()

        if await self.start():
            logger.info("Browser restarted successfully")
            return True

        logger.error("Failed to restart browser")
        return False

    def _is_page_valid(self) -> bool:
        """Check if the page is still valid and not closed."""
        try:
            return self._page is not None and not self._page.is_closed()
        except Exception as exc:
            logger.debug(f"page validity check failed: {exc}")
            return False

    # ------------------------------------------------------------------
    # Response helpers
    # ------------------------------------------------------------------

    def _success(self, data: dict, *, tool: str = "", reason: str = "") -> str:
        """Create a Standard Envelope success JSON response."""
        return tool_success_response(tool, reason, data)

    def _error(
        self,
        message: str,
        *,
        recovery: bool = False,
        how_to_fix: str | None = None,
        tool: str = "",
        reason: str = "",
    ) -> str:
        """Create a Standard Envelope error JSON response."""
        exc = BrowserError(message)
        exc.recoverable = recovery
        if how_to_fix is not None:
            exc.how_to_fix = how_to_fix
        elif recovery:
            exc.how_to_fix = "Browser crashed and was restarted. Retry the action."
        return tool_error_response(tool=tool, reason=reason, exc=exc)

    async def _guard_request(self, route: Route) -> None:
        """Block browser requests to non-public addresses."""
        url = route.request.url
        if url.startswith(("about:", "data:", "blob:")):
            await route.continue_()
            return
        try:
            allowed = await _is_public_http(url)
        except Exception as exc:
            logger.warning(f"SSRF check failed for {url}: {exc}")
            allowed = False
        if allowed:
            await route.continue_()
            return
        logger.warning(f"Blocked non-public browser request: {url}")
        await route.abort("blockedbyclient")

    def _persist_content(self, content: str, url: str, action: str) -> Path:
        """Write content to a timestamped file and return the path.

        Args:
            content: Text content to persist.
            url: URL the content came from (used for filename hash).
            action: Action label (e.g. "open", "click").

        Returns:
            Path to the written file.
        """
        path = _build_content_filepath(url, action)
        path.write_text(content, encoding="utf-8")
        cleanup_old_files(BROWSER_CONTENT_DIR)
        return path

    async def _safe_title(self) -> str:
        """Get page title with fallback to 'Unknown'."""
        try:
            if self._is_page_valid():
                return await cast(Page, self._page).title()
        except Exception as exc:
            logger.debug(f"page title fetch failed: {exc}")
        return "Unknown"

    def _content_response(
        self,
        content: str,
        url: str,
        title: str,
        content_path: Path,
        *,
        tool: str = "",
        reason: str = "",
    ) -> str:
        """Build the standard content JSON response.

        Args:
            content: Page text content.
            url: Current page URL.
            title: Page title.
            content_path: Path where content was persisted.
            tool: Tool name for the response envelope.
            reason: Agent reason for the response envelope.

        Returns:
            JSON string with page metadata.
        """
        return self._success(
            {
                "url": url,
                "title": title,
                "content_file": str(content_path),
                "content_preview": (
                    content[:500] + "..." if len(content) > 500 else content
                ),
                "content_size": len(content),
            },
            tool=tool,
            reason=reason,
        )

    # ------------------------------------------------------------------
    # Recovery wrapper
    # ------------------------------------------------------------------

    async def _with_recovery(
        self,
        action_name: str,
        fn: Callable[[Page], Awaitable[str]],
        *,
        tool: str = "",
        reason: str = "",
    ) -> str:
        """Run *fn* with page validation, serialisation, and crash recovery.

        All page operations are serialised through ``_page_lock`` because
        The browser serves a single page — concurrent navigations destroy
        each other's execution context.

        Ensures a valid page before calling *fn(page)*. If *fn* raises
        and the page has crashed, the browser is restarted and a
        recovery error is returned so the caller can retry.

        Args:
            action_name: Human-readable label for log messages.
            fn: Async callable that receives the current Page and
                returns a JSON string result.
            tool: Tool name for the response envelope.
            reason: Agent reason for the response envelope.

        Returns:
            JSON string — either the result of *fn* or an error.
        """
        async with self._page_lock:
            if not await self._ensure_page():
                return self._error(
                    "Browser not available",
                    tool=tool,
                    reason=reason,
                    how_to_fix=(
                        "Install the browser with 'aria browser download' "
                        "and restart the app."
                    ),
                )

            try:
                return await fn(cast(Page, self._page))
            except Exception as e:
                logger.error(f"{action_name} error: {e}")
                if not self._is_page_valid():
                    logger.warning(
                        f"Browser crashed during {action_name}, attempting restart..."
                    )
                    if await self._ensure_page():
                        return self._error(
                            str(e), recovery=True, tool=tool, reason=reason
                        )
                return self._error(
                    str(e),
                    tool=tool,
                    reason=reason,
                    how_to_fix="Use `ax web fetch` as a fallback.",
                )

    # ------------------------------------------------------------------
    # Browser actions
    # ------------------------------------------------------------------

    async def navigate(
        self,
        url: str,
        *,
        tool: str = "",
        reason: str = "",
    ) -> str:
        """Navigate to URL and return rendered content.

        Args:
            url: URL to navigate to.
            tool: Tool name for the response envelope.
            reason: Agent reason for the response envelope.

        Returns:
            JSON string with page content and metadata.
        """

        async def _do_navigate(page: Page) -> str:
            # A host that just failed DNS/no-route/SSL would only spend the
            # full navigation timeout again here; fail fast instead.
            try:
                ensure_host_reachable(url)
            except HostUnreachableError as exc:
                return tool_error_response(tool=tool, reason=reason, exc=exc)
            await page.goto(
                url,
                timeout=NAVIGATION_TIMEOUT * 1000,
                wait_until="commit",
            )
            try:
                await page.wait_for_load_state(
                    DEFAULT_WAIT_STRATEGY,
                    timeout=BROWSER_COMMAND_TIMEOUT * 1000,
                )
            except Exception:
                logger.warning(
                    f"Load state {DEFAULT_WAIT_STRATEGY} not reached; "
                    "extracting content anyway"
                )

            content = await get_text_content(page)

            if is_navigation_failed(content, page.url):
                fail_reason = content if content else "Navigation failed"
                logger.error(f"Navigation failed: {fail_reason}")
                return self._error(
                    fail_reason,
                    tool=tool,
                    reason=reason,
                    how_to_fix="Use `ax web fetch` as a fallback, or retry.",
                )

            content_path = self._persist_content(content, page.url, "visit")
            title = await self._safe_title()
            return self._content_response(
                content,
                page.url,
                title,
                content_path,
                tool=tool,
                reason=reason,
            )

        return await self._with_recovery(
            "navigate", _do_navigate, tool=tool, reason=reason
        )

    async def click(
        self,
        selector: str,
        *,
        tool: str = "",
        reason: str = "",
    ) -> str:
        """Click element by CSS selector and return updated content.

        Args:
            selector: CSS selector for element to click.
            tool: Tool name for the response envelope.
            reason: Agent reason for the response envelope.

        Returns:
            JSON string with updated page content.
        """

        async def _do_click(page: Page) -> str:
            timeout_ms = BROWSER_COMMAND_TIMEOUT * 1000
            await page.click(selector, timeout=timeout_ms)
            await page.wait_for_load_state(DEFAULT_WAIT_STRATEGY, timeout=timeout_ms)

            content = await get_text_content(page)
            content_path = self._persist_content(content, page.url, "click")
            title = await self._safe_title()
            return self._content_response(
                content,
                page.url,
                title,
                content_path,
                tool=tool,
                reason=reason,
            )

        return await self._with_recovery("click", _do_click, tool=tool, reason=reason)

    async def screenshot(
        self,
        *,
        full_page: bool = True,
        tool: str = "",
        reason: str = "",
    ) -> str:
        """Capture the current page as a PNG.

        Args:
            full_page: Capture the full scrollable page instead of the viewport.
            tool: Tool name for the response envelope.
            reason: Agent reason for the response envelope.

        Returns:
            JSON string with the screenshot path and metadata.
        """

        async def _do_screenshot(page: Page) -> str:
            timeout_ms = BROWSER_COMMAND_TIMEOUT * 1000
            screenshot_path = _build_content_filepath(page.url, "screenshot", ".png")
            try:
                await page.screenshot(
                    path=str(screenshot_path),
                    full_page=full_page,
                    timeout=timeout_ms,
                )
            except Exception:
                screenshot_path.unlink(missing_ok=True)
                raise

            title = await self._safe_title()
            return self._success(
                {
                    "url": page.url,
                    "title": title,
                    "screenshot_file": str(screenshot_path),
                    "content_type": "image/png",
                    "size_bytes": screenshot_path.stat().st_size,
                    "full_page": full_page,
                },
                tool=tool,
                reason=reason,
            )

        return await self._with_recovery(
            "screenshot", _do_screenshot, tool=tool, reason=reason
        )

    async def close_page(
        self,
        *,
        tool: str = "",
        reason: str = "",
    ) -> str:
        """Close the current page by navigating to about:blank.

        The browser serves a single page, so "closing" means
        navigating to a blank page. The browser stays running.

        Args:
            tool: Tool name for the response envelope.
            reason: Agent reason for the response envelope.

        Returns:
            JSON string confirming the page was closed.
        """

        async def _do_close(page: Page) -> str:
            timeout_ms = BROWSER_COMMAND_TIMEOUT * 1000
            await page.goto(
                "about:blank",
                timeout=timeout_ms,
                wait_until="commit",
            )
            return self._success(
                {
                    "status": "closed",
                    "message": "Page closed (navigated to about:blank)",
                },
                tool=tool,
                reason=reason,
            )

        return await self._with_recovery(
            "close_page", _do_close, tool=tool, reason=reason
        )
