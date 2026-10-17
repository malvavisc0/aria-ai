"""Logging configuration for the Aria web UI."""

from __future__ import annotations

import logging

from loguru import logger

from aria.config.folders import LOG_FORMAT
from aria.config.folders import Debug as DebugConfig

_HEALTH_ENDPOINTS = ("/health",)


class _LogSinks:
    log_sink_id: int | None = None
    tool_call_sink_id: int | None = None


_sinks = _LogSinks()


class _HealthCheckFilter(logging.Filter):
    """Logging filter to suppress health check endpoint requests.

    Filters out noisy health check requests from uvicorn access logs
    to reduce log verbosity while still capturing other access logs.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return not any(ep in msg for ep in _HEALTH_ENDPOINTS)


def _init_logging() -> None:
    """Configure loguru file sinks and stdlib logger filters."""

    logger.remove()

    log_path = DebugConfig.logs_path
    # Always store INFO+ to avoid DEBUG log spam (WebSocket frames, etc.)
    _sinks.log_sink_id = logger.add(
        log_path,
        rotation="10 MB",
        level="INFO",  # Never store DEBUG to keep logs clean
        format=LOG_FORMAT,
    )

    # Dedicated sink for tool-call debug logs (keeps main log clean).
    # Filter uses the bound "tool_call" extra field set by log_tool_call
    # decorator — precise match instead of fragile string search.
    _sinks.tool_call_sink_id = logger.add(
        DebugConfig.logs_path.parent / "tools.log",
        rotation="10 MB",
        level="DEBUG",
        filter=lambda r: r["extra"].get("tool_call", False),
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | {message}",
    )
    logging.getLogger("uvicorn.access").addFilter(_HealthCheckFilter())
    # Suppress WebSocket frame debug logs (TEXT/PING/PONG/keepalive spam)
    for _ws_logger_name in (
        "websockets",
        "uvicorn.protocol.websockets",
        "uvicorn.protocols.websockets",
    ):
        logging.getLogger(_ws_logger_name).setLevel(logging.WARNING)


def _remove_log_sinks() -> None:
    if _sinks.log_sink_id is not None:
        logger.remove(_sinks.log_sink_id)
        _sinks.log_sink_id = None
    if _sinks.tool_call_sink_id is not None:
        logger.remove(_sinks.tool_call_sink_id)
        _sinks.tool_call_sink_id = None
