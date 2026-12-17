"""HTTP request tool for making API calls."""

from urllib.parse import urljoin
from uuid import uuid4

import httpx
from loguru import logger

from aria.tools import Reason, err, ok
from aria.tools._network_guard import (
    HostUnreachableError,
    URLNotPublicError,
    redirect_request,
    validate_public_url,
)
from aria.tools._output import cleanup_old_files
from aria.tools.constants import (
    BASE_DIR,
    DEFAULT_TIMEOUT,
    MAX_FILE_SIZE,
    MAX_TIMEOUT,
)
from aria.tools.decorators import log_tool_call

HTTP_OUTPUT_DIR = BASE_DIR / "http"
HTTP_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
_MAX_REDIRECTS = 5
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}


def _declared_content_length(response: httpx.Response) -> int | None:
    """Return the Content-Length when the server declared a usable one."""
    raw = response.headers.get("content-length")
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _persist_http_body(response: httpx.Response) -> tuple[str, int, str]:
    """Persist the response body verbatim.

    Binary bodies are saved as raw bytes (a lossy ``response.text`` decode
    would corrupt them) with an extension derived from the content type;
    the reported size counts bytes, not characters.
    """
    content_type = response.headers.get("content-type", "").split(";", 1)[0].strip()
    is_text = (
        content_type.startswith("text/")
        or "json" in content_type
        or ("xml" in content_type)
    )
    if is_text:
        suffix = ".json" if "json" in content_type else ".txt"
        body_text = response.text
        file_path = HTTP_OUTPUT_DIR / f"response_{uuid4().hex}{suffix}"
        file_path.write_text(body_text, encoding="utf-8")
        size = len(body_text.encode("utf-8"))
        cleanup_old_files(HTTP_OUTPUT_DIR)
        return str(file_path), size, content_type or "text/plain"

    suffix = _binary_suffix(content_type)
    body_bytes = response.content
    file_path = HTTP_OUTPUT_DIR / f"response_{uuid4().hex}{suffix}"
    file_path.write_bytes(body_bytes)
    cleanup_old_files(HTTP_OUTPUT_DIR)
    return str(file_path), len(body_bytes), content_type


def _binary_suffix(content_type: str) -> str:
    """Best-effort file extension for a non-text content type."""
    mapping = {
        "application/pdf": ".pdf",
        "application/zip": ".zip",
        "application/gzip": ".gz",
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/gif": ".gif",
        "image/svg+xml": ".svg",
        "image/webp": ".webp",
        "application/octet-stream": ".bin",
    }
    return mapping.get(content_type, ".bin")


# Allowed HTTP methods
_ALLOWED_METHODS = {"GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"}


def _request_with_guarded_redirects(
    client: httpx.Client,
    method: str,
    url: str,
    headers: dict[str, str] | None,
    body: str | None,
) -> httpx.Response:
    """Send a request, validating every redirect target before following it.

    ``follow_redirects=True`` would let a public URL redirect to loopback or
    a cloud metadata endpoint after the first check. Each hop is validated
    against the SSRF guard instead, and each hop's method and headers are
    rebuilt with httpx's redirect policy so caller credentials are never
    replayed to a redirect target.
    """
    current_method = method
    current_body = body
    current_url = url
    current_headers = headers
    for _ in range(_MAX_REDIRECTS + 1):
        validate_public_url(current_url)
        response = client.request(
            current_method,
            current_url,
            headers=current_headers,
            content=current_body,
        )
        if response.status_code not in _REDIRECT_STATUSES:
            return response
        location = response.headers.get("location")
        if not location:
            raise ValueError("Redirect response missing Location header")
        next_url = urljoin(current_url, location)
        next_method, current_headers = redirect_request(
            response.status_code,
            current_method,
            current_url,
            next_url,
            current_headers,
        )
        if next_method != current_method:
            current_body = None
        current_method = next_method
        current_url = next_url
    raise ValueError(f"Too many redirects (max {_MAX_REDIRECTS})")


@log_tool_call
def http_request(
    reason: Reason,
    method: str,
    url: str,
    headers: dict[str, str] | None = None,
    body: str | None = None,
    timeout: int | None = None,
) -> str:
    """Make HTTP requests to web APIs with redirect following.

    When to use:
        - Call REST APIs, fetch JSON data, or interact with web services.
        - Do NOT use for browsing websites — use `visit_url`.
        - Do NOT use for downloading files — use `download`.

    Args:
        reason: Required. Brief explanation of why you are making this request.
        method: GET | POST | PUT | DELETE | PATCH | HEAD | OPTIONS.
        url: The URL to request.
        headers: Optional request headers (dict).
        body: Optional request body string (for POST/PUT/PATCH).
        timeout: Timeout in seconds (default: 30, capped at MAX_TIMEOUT
            (default 600)).

    Returns:
        JSON with status_code, headers, final url, saved body file path.
    """
    method = method.upper().strip()

    if method not in _ALLOWED_METHODS:
        return err(
            tool="http_request",
            reason=reason,
            code="invalid_method",
            message=f"Method '{method}' not allowed.",
            how_to_fix=f"Use one of: {', '.join(sorted(_ALLOWED_METHODS))}.",
        )

    actual_timeout = min(
        timeout if timeout is not None else DEFAULT_TIMEOUT,
        MAX_TIMEOUT,
    )

    try:
        with httpx.Client(
            timeout=actual_timeout,
            follow_redirects=False,
        ) as client:
            response = _request_with_guarded_redirects(
                client, method, url, headers, body
            )

        declared_size = _declared_content_length(response)
        if declared_size is not None and declared_size > MAX_FILE_SIZE:
            return err(
                tool="http_request",
                reason=reason,
                code="body_too_large",
                message=(
                    f"Response body declares {declared_size} bytes, over the "
                    f"{MAX_FILE_SIZE}-byte cap."
                ),
                how_to_fix="Use the download tool, which streams to disk.",
            )

        body_file, body_size, content_type = _persist_http_body(response)

        if response.status_code >= 400:
            logger.warning(
                f"http_request: HTTP {response.status_code} from {response.url}"
            )
            return err(
                tool="http_request",
                reason=reason,
                code="http_error",
                message=(
                    f"HTTP {response.status_code}: {response.reason_phrase or 'error'}"
                ),
                how_to_fix=(
                    "Read body_file for the response body; check the URL, "
                    "method, and headers."
                ),
                status_code=response.status_code,
                url=str(response.url),
                body_file=body_file,
                body_size=body_size,
                content_type=content_type,
            )

        return ok(
            tool="http_request",
            reason=reason,
            data={
                "status_code": response.status_code,
                "headers": dict(response.headers),
                "url": str(response.url),
                "body_file": body_file,
                "body_size": body_size,
                "content_type": content_type,
            },
        )

    except URLNotPublicError as exc:
        return err(
            tool="http_request",
            reason=reason,
            code=exc.code,
            message=str(exc),
            how_to_fix=exc.how_to_fix,
        )
    except HostUnreachableError as exc:
        # The guard proved this host unreachable moments ago; its advice
        # (do not retry) must survive instead of the generic "retry" hint.
        return err(
            tool="http_request",
            reason=reason,
            code=exc.code,
            message=str(exc),
            how_to_fix=exc.how_to_fix,
        )
    except httpx.TimeoutException:
        return err(
            tool="http_request",
            reason=reason,
            code="timeout",
            message=f"Request timed out after {actual_timeout}s",
            how_to_fix=(
                f"Raise timeout (max {MAX_TIMEOUT}s), or retry when the "
                "server is reachable."
            ),
        )
    except httpx.ConnectError as exc:
        return err(
            tool="http_request",
            reason=reason,
            code="connection_failed",
            message=f"Connection failed: {exc}",
            how_to_fix="Check the URL and network connectivity, then retry.",
        )
    except Exception as exc:
        logger.exception("HTTP request failed")
        return err(
            tool="http_request",
            reason=reason,
            code="request_failed",
            message=f"Request failed: {exc}",
            how_to_fix="Verify the request arguments and retry.",
        )
