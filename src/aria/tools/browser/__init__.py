"""Browser automation tools using a self-contained headless browser.

This module provides tools for web browsing and interaction using
a self-contained headless browser with Playwright CDP, rendering, and
screenshots.
The browser is managed at the application level and started during
app startup.

Tools:
    visit_url: Navigate to a URL and persist page content
    browser_click: Click elements by CSS selector
    browser_close: Close the current page
    browser_screenshot: Capture the current page as a PNG

Example:
    ```python
    from aria.tools.browser import visit_url, browser_click

    # Visit a URL
    result = visit_url("Reading docs", "https://example.com")

    # Click an element by CSS selector
    result = browser_click("Accepting cookies", "button.accept")
    ```
"""

from aria.tools.browser.functions import (
    browser_click,
    browser_close,
    browser_screenshot,
    visit_url,
)

__all__ = [
    "browser_click",
    "browser_close",
    "browser_screenshot",
    "visit_url",
]
