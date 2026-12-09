"""Browser automation tools using a self-contained headless browser with Playwright CDP.

Tools for:
1. Visiting URLs and getting page content
2. Clicking elements (accept cookies, pagination, etc.)
3. Capturing page screenshots

The browser is started automatically when the Aria server starts.
The browser binary must be installed first:
    aria browser download

Example:
    ```python
    from aria.tools.browser import visit_url, browser_click

    # Visit a URL and get page content
    result = visit_url("Reading documentation", "https://example.com")

    # Click an element by CSS selector
    result = browser_click("Accepting cookies", "button.accept")
    ```
"""

from urllib.parse import urlparse

from aria.tools import Reason, err, get_function_name
from aria.tools.browser.manager import BrowserManager, get_browser_manager
from aria.tools.decorators import log_tool_call


def _get_manager(tool: str, reason: str) -> BrowserManager | str:
    """Return the running browser manager, or a structured error response."""
    manager = get_browser_manager()
    if manager is None:
        return err(
            tool=tool,
            reason=reason,
            code="browser_unavailable",
            message="Browser is not available.",
            how_to_fix=(
                "Install the browser with 'aria browser download' and "
                "restart the app, or fall back to `ax web fetch`."
            ),
        )
    if not manager.is_running:
        return err(
            tool=tool,
            reason=reason,
            code="browser_not_running",
            message="Browser is not running.",
            how_to_fix=(
                "The browser starts at app startup; check the server logs, "
                "then fall back to `ax web fetch`."
            ),
        )
    return manager


@log_tool_call
async def visit_url(reason: Reason, url: str) -> str:
    """Visit a URL in the headless browser and capture rendered content.

    Use `web fetch` first for static HTML pages; use this only when the
    page needs JavaScript rendering, consent flows, or anti-bot handling
    that a plain HTTP fetch cannot get through. Never parallelize visits —
    one browser, one page.

    Fall back to `web fetch` when:
        - The URL points to a binary file (PDF, image, archive, media), or
        - `visit_url` fails and you need the raw content.

    Do not use this for plain API/JSON calls.

    Args:
        reason: Required. Brief explanation of why you are visiting this URL.
        url: URL to navigate to.

    Returns:
        JSON with page metadata and a saved content file path.
    """
    parsed = urlparse(url)
    if not parsed.scheme or not parsed.netloc:
        return err(
            tool=get_function_name(),
            reason=reason,
            code="invalid_url",
            message=f"Invalid URL format: {url!r}",
            how_to_fix="Pass a full URL including scheme, e.g. https://example.com.",
        )
    if parsed.scheme not in ("http", "https"):
        # Same scheme restriction the download tool enforces: file:/data:
        # URLs would turn the browser into a local-file disclosure channel.
        return err(
            tool=get_function_name(),
            reason=reason,
            code="unsupported_scheme",
            message=f"Only HTTP and HTTPS URLs are supported (got {parsed.scheme!r})",
            how_to_fix="Use an http:// or https:// URL.",
        )
    manager = _get_manager(get_function_name(), reason)
    if isinstance(manager, str):
        return manager
    return await manager.navigate(
        url,
        tool=get_function_name(),
        reason=reason,
    )


@log_tool_call
async def browser_click(
    reason: Reason,
    selector: str,
) -> str:
    """Click an element on the current browser page.

    Use this after ``visit_url`` for consent banners, pagination, or reveal
    interactions. An active page must already exist.

    Args:
        reason: Required. Brief explanation of why you are clicking this element.
        selector: CSS selector for the target element.

    Returns:
        JSON with updated page metadata after the click.
    """
    manager = _get_manager(get_function_name(), reason)
    if isinstance(manager, str):
        return manager
    return await manager.click(
        selector,
        tool=get_function_name(),
        reason=reason,
    )


@log_tool_call
async def browser_screenshot(
    reason: Reason,
    full_page: bool = True,
) -> str:
    """Capture the current browser page as a PNG screenshot for the user.

    Save a visual snapshot under the workspace browser directory where
    the user can open it. You cannot view the image yourself, so keep
    using text extraction for anything you need to read.

    Args:
        reason: Required. Brief explanation of why you are taking a screenshot.
        full_page: Capture the full scrollable page (default) or only the viewport.

    Returns:
        JSON with the screenshot file path, URL, title, and size.
    """
    manager = _get_manager(get_function_name(), reason)
    if isinstance(manager, str):
        return manager
    return await manager.screenshot(
        full_page=full_page,
        tool=get_function_name(),
        reason=reason,
    )


@log_tool_call
async def browser_close(reason: Reason) -> str:
    """Close the current browser page.

    When to use:
        - Use this after you're done interacting with a page that was
          visited with `visit_url`.
        - Closes the current page by navigating to about:blank. The
          browser itself stays running for future use.

    Args:
        reason: Required. Brief explanation of why you are closing the page.

    Returns:
        JSON confirming the page was closed.
    """
    manager = _get_manager(get_function_name(), reason)
    if isinstance(manager, str):
        return manager
    return await manager.close_page(
        tool=get_function_name(),
        reason=reason,
    )
