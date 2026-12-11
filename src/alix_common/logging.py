"""Request-scoped tracing, single-line structured logs, and stage timers."""

import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from uuid import uuid4

_request_id: ContextVar[str] = ContextVar("request_id", default="-")


def get_request_id() -> str:
    return _request_id.get()


def set_request_id(request_id: str | None = None) -> str:
    value = uuid4().hex[:12] if request_id is None else request_id
    _request_id.set(value)
    return value


@contextmanager
def request_context(request_id: str | None = None) -> Iterator[str]:
    value = uuid4().hex[:12] if request_id is None else request_id
    token = _request_id.set(value)
    try:
        yield value
    finally:
        _request_id.reset(token)


class JSONFormatter(logging.Formatter):
    """Format a complete record as one JSON line, including escaped tracebacks."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", get_request_id()),
            "message": record.getMessage(),
        }
        for field in ("stage", "elapsed_ms", "error_code", "extra_data"):
            if hasattr(record, field):
                payload[field] = getattr(record, field)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


class HumanReadableFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, UTC).isoformat()
        request_id = getattr(record, "request_id", get_request_id())
        parts = [
            timestamp,
            record.levelname,
            record.name,
            f"[request_id={request_id}]",
            record.getMessage(),
        ]
        for field in ("stage", "elapsed_ms", "error_code", "extra_data"):
            if hasattr(record, field):
                parts.append(f"{field}={getattr(record, field)}")
        if record.exc_info:
            parts.append(self.formatException(record.exc_info))
        return " ".join(parts)


@contextmanager
def track_stage(logger: logging.Logger, stage: str, **metadata: object) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    except Exception as exc:
        logger.error(
            "Stage failed",
            extra={
                "stage": stage,
                "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
                "error_code": type(exc).__name__,
                "extra_data": metadata,
            },
        )
        raise
    else:
        logger.info(
            "Stage completed",
            extra={
                "stage": stage,
                "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
                "extra_data": metadata,
            },
        )


def setup_logging(level: str = "INFO", json_output: bool = False) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JSONFormatter() if json_output else HumanReadableFormatter())
    logging.basicConfig(level=level.upper(), handlers=[handler], force=True)
