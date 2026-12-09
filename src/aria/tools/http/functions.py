"""HTTP request tool for making API calls."""

from uuid import uuid4

import httpx
from loguru import logger

from aria.tools import Reason, err, ok
from aria.tools.constants import (
    BASE_DIR,
    DEFAULT_TIMEOUT,
    MAX_TIMEOUT,
)
from aria.tools.decorators import log_tool_call

HTTP_OUTPUT_DIR = BASE_DIR / "http"
HTTP_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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
        return str(file_path), size, content_type or "text/plain"

    suffix = _binary_suffix(content_type)
    body_bytes = response.content
    file_path = HTTP_OUTPUT_DIR / f"response_{uuid4().hex}{suffix}"
    file_path.write_bytes(body_bytes)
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
            follow_redirects=True,
        ) as client:
            response = client.request(
                method=method,
                url=url,
                headers=headers,
                content=body,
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
