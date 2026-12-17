"""URL classification: file download vs website browsing.

Provides a single ``classify_url()`` function that inspects a URL's path
extension and, if needed, sends a HEAD request to determine the
Content-Type.  The result drives the unified ``ax web fetch`` command so
that Aria never has to decide between ``download`` and ``visit_url`` —
the dispatcher routes automatically.
"""

import enum
from urllib.parse import urljoin, urlparse

import httpx
from loguru import logger

from aria.tools._network_guard import validate_public_url
from aria.tools.errors import ToolError

# Extensions that always indicate a downloadable file
_FILE_EXTENSIONS = {
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".bz2",
    ".xz",
    ".7z",
    ".rar",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".bmp",
    ".svg",
    ".webp",
    ".ico",
    ".mp3",
    ".mp4",
    ".avi",
    ".mkv",
    ".wav",
    ".flac",
    ".ogg",
    ".csv",
    ".xlsx",
    ".xls",
    ".docx",
    ".doc",
    ".pptx",
    ".ppt",
    ".json",
    ".xml",
    ".yaml",
    ".yml",
    ".toml",
    ".exe",
    ".dmg",
    ".deb",
    ".rpm",
    # Lowercase: the URL path is lowercased before matching, so a
    # mixed-case entry here could never hit.
    ".appimage",
    ".whl",
    ".egg",
    ".iso",
}

# Content-Types that indicate a downloadable file
_FILE_CONTENT_TYPES = {
    "application/pdf",
    "application/zip",
    "application/gzip",
    "application/x-tar",
    "application/octet-stream",
    "application/vnd.openxmlformats-officedocument",
}

# Content-Types that indicate a website
_WEBSITE_CONTENT_TYPES = {"text/html", "application/xhtml+xml"}

# Redirects are followed manually, one guarded hop at a time.
_MAX_REDIRECT_HOPS = 5
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}


class URLType(enum.Enum):
    FILE = "file"
    WEBSITE = "website"


def classify_url(url: str, timeout: float = 5.0) -> URLType:
    """Classify a URL as a file download or a website.

    Strategy:
        1. Check URL path extension against known file types
        2. Send a guarded HEAD request and check Content-Type header
        3. Fall back to WEBSITE if ambiguous

    Every probe (and every redirect hop) passes the SSRF guard, so the
    classification itself can never reach a private address.

    Args:
        url: The URL to classify.
        timeout: HEAD request timeout in seconds.

    Returns:
        ``URLType.FILE`` or ``URLType.WEBSITE``.

    Raises:
        ToolError: When the URL is not public/http(s), per the guard.
    """
    parsed = urlparse(url)
    path = parsed.path.lower()

    # Rule 1: Known file extension in URL
    for ext in _FILE_EXTENSIONS:
        if path.endswith(ext):
            return URLType.FILE

    # Rule 2: HEAD request content-type sniffing
    try:
        validate_public_url(url)
        with httpx.Client(timeout=timeout, follow_redirects=False) as client:
            current_url = url
            resp = client.head(current_url)
            for _ in range(_MAX_REDIRECT_HOPS):
                if resp.status_code not in _REDIRECT_STATUSES:
                    break
                location = resp.headers.get("location")
                if not location:
                    break
                current_url = urljoin(current_url, location)
                validate_public_url(current_url)
                resp = client.head(current_url)
            # An error response (405/404/403 against HEAD, say) carries an
            # HTML error page whose content-type would misroute the URL.
            if resp.is_success:
                content_type = (
                    resp.headers.get("content-type", "").lower().split(";")[0].strip()
                )

                if any(content_type.startswith(ft) for ft in _FILE_CONTENT_TYPES):
                    return URLType.FILE
                if any(content_type.startswith(wt) for wt in _WEBSITE_CONTENT_TYPES):
                    return URLType.WEBSITE

                # Binary content types → file
                if content_type.startswith(
                    ("image/", "audio/", "video/", "application/")
                ):
                    return URLType.FILE
    except ToolError:
        # Guard violations are the caller's problem, not a signal about
        # the URL's type.
        raise
    except httpx.HTTPError as exc:
        logger.debug(f"url classifier: probe failed, defaulting to WEBSITE: {exc}")

    # Rule 3: Default to website (safer — browser can handle both)
    return URLType.WEBSITE
