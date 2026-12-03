"""Logging configuration for the Aria runtime."""

from __future__ import annotations

import logging
import sys

from loguru import logger

from aria.config.folders import LOG_FORMAT
from aria.config.folders import Debug as DebugConfig

_HEALTH_ENDPOINTS = ("/health",)


class _LogSinks:
    log_sink_id: int | None = None
    tool_call_sink_id: int | None = None
    console_sink_id: int | None = None


_sinks = _LogSinks()


class _HealthCheckFilter(logging.Filter):
    """Suppress noisy health-check requests from uvicorn access logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return not any(endpoint in msg for endpoint in _HEALTH_ENDPOINTS)


def _init_logging(*, console: bool = False) -> None:
    """Configure loguru file sinks and optional console output."""
    from aria.config import DEBUG

    logger.remove()

    _sinks.log_sink_id = logger.add(
        DebugConfig.logs_path,
        rotation="10 MB",
        level="DEBUG" if DEBUG else "INFO",
        format=LOG_FORMAT,
    )
    _sinks.tool_call_sink_id = logger.add(
        DebugConfig.logs_path.parent / "tools.log",
        rotation="10 MB",
        level="DEBUG",
        filter=lambda record: record["extra"].get("tool_call", False),
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | {message}",
    )
    if console:
        _sinks.console_sink_id = logger.add(
            sys.stderr,
            level="INFO",
            format="{time:HH:mm:ss} | {level: <7} | {message}",
            colorize=sys.stderr.isatty(),
        )

    logging.getLogger("uvicorn.access").addFilter(_HealthCheckFilter())
    for name in (
        "aiosqlite",
        "asyncio",
        "chromadb",
        "sentence_transformers",
        "transformers",
        "websockets",
        "uvicorn.protocol.websockets",
        "uvicorn.protocols.websockets",
    ):
        logging.getLogger(name).setLevel(logging.WARNING)


def _remove_log_sinks() -> None:
    for attr in ("log_sink_id", "tool_call_sink_id", "console_sink_id"):
        sink_id = getattr(_sinks, attr)
        if sink_id is not None:
            logger.remove(sink_id)
            setattr(_sinks, attr, None)
