"""Page content extraction and validation helpers."""

from loguru import logger
from playwright.async_api import Page


def is_navigation_failed(content: str, url: str) -> bool:
    """Check if navigation produced valid content.

    Args:
        content: The page content to check.
        url: The current page URL.

    Returns:
        True if navigation failed, False otherwise.
    """
    if not content or not content.strip():
        return True
    if url == "about:blank":
        return True
    error_patterns = [
        "Navigation failed",
        "Navigation failedReason:",
        "net::ERR_",
        "This page cannot be loaded",
    ]
    return any(pattern in content for pattern in error_patterns)


async def get_text_content(page: Page) -> str:
    """Extract cleaned page text content.

    Removes script, style, nav, footer, and other non-content elements,
    then collapses whitespace. Falls back to raw HTML on evaluation errors.
    """
    try:
        content = await page.evaluate(
            """
            () => {
                const clean = (root) => {
                    if (!root) return '';
                    const clone = root.cloneNode(true);
                    const remove = [
                        'script',
                        'style',
                        'noscript',
                        'nav',
                        'footer',
                        'aside',
                        '[role="navigation"]',
                        '[aria-label*="cookie" i]',
                        '[class*="cookie" i]',
                        '[id*="cookie" i]',
                        '[class*="subscribe" i]',
                        '[class*="newsletter" i]',
                        '[class*="related" i]',
                        '[class*="recommend" i]',
                        '[class*="share" i]',
                        '[class*="social" i]',
                        '[class*="comment" i]'
                    ];
                    remove.forEach(sel => {
                        clone
                            .querySelectorAll(sel)
                            .forEach(el => el.remove());
                    });
                    return clone.innerText || clone.textContent || '';
                };

                return clean(document.body);
            }
            """,
        )
        lines = (line.strip() for line in content.splitlines())
        return "\n".join(line for line in lines if line)

    except Exception as e:
        logger.warning(f"Error getting page content: {e}")
        return await page.content()
