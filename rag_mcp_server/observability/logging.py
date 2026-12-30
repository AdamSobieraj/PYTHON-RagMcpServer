"""Log configuration: structlog bridged onto stdlib logging, stderr-only.

stdout is the MCP protocol channel for the stdio transport, so **all** log
output goes to stderr. The structlog -> stdlib bridge means third-party
loggers (httpx, boto3, qdrant_client, ...) share the same stream and the same
final processor chain, which includes the PII mask.

``configure_logging`` is idempotent: calling it again (e.g. once at import
with defaults, once from the composition root with profiled config) replaces
the installed handler instead of duplicating it.
"""

from __future__ import annotations

import logging
import sys
from typing import IO

import structlog
from structlog.typing import EventDict

from rag_mcp_server.observability.masking import mask_pii

_HANDLER_NAME = "rag-mcp-structlog"

_LEVELS = frozenset({"debug", "info", "warning", "error"})

# Third-party libraries are verbose at INFO; RAG traffic does not need it.
_NOISY_LOGGERS = (
    "boto3",
    "botocore",
    "fastmcp",
    "httpcore",
    "httpx",
    "mcp",
    "qdrant_client",
    "s3transfer",
    "urllib3",
    "websockets",
)


def _mask_event(logger: object, method_name: str, event_dict: EventDict) -> EventDict:
    """Mask PII in the event string and every string value before rendering.

    Also masks ``positional_args`` (stdlib %-style calls such as
    ``logger.info("Kontakt: %s", email)``) because the renderer substitutes
    them into the event *after* this processor runs.
    """
    event_dict["event"] = mask_pii(event_dict.get("event"))
    for key, value in list(event_dict.items()):
        if isinstance(value, str):
            event_dict[key] = mask_pii(value)
        elif isinstance(value, tuple) and all(isinstance(item, str) for item in value):
            event_dict[key] = tuple(mask_pii(item) for item in value)
    return event_dict


def configure_logging(
    *,
    level: str = "info",
    json_output: bool = False,
    stream: IO[str] | None = None,
) -> None:
    """Configure structlog + the stdlib root logger; safe to call repeatedly.

    Args:
        level: one of ``debug``/``info``/``warning``/``error`` (case-insensitive).
        json_output: render JSON lines (production) instead of console output (dev).
        stream: sink for all log output; defaults to ``sys.stderr``. Injectable
            for tests.
    """
    level_name = level.strip().lower()
    if level_name not in _LEVELS:
        raise ValueError(f"unknown log level: {level!r} (expected one of: {', '.join(sorted(_LEVELS))})")
    sink = stream if stream is not None else sys.stderr

    if json_output:
        renderer: structlog.types.Processor = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=False)

    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.format_exc_info,
            _mask_event,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            renderer,
        ],
        foreign_pre_chain=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.stdlib.ExtraAdder(),
        ],
    )
    handler = logging.StreamHandler(sink)
    handler.name = _HANDLER_NAME
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers = [h for h in root.handlers if getattr(h, "name", None) != _HANDLER_NAME]
    root.addHandler(handler)
    root.setLevel(level_name.upper())

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
