"""Structured JSON logging to stderr. Never pass PII or secrets into log records."""

from __future__ import annotations

import json
import logging
import math
import os
import sys
from typing import Any

_STANDARD = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}
_SLOW_MASK_MS = 1000


def _duration(record: logging.LogRecord, field: str) -> float | None:
    value = record.__dict__.get(field)
    if type(value) is not int and type(value) is not float:
        return None
    try:
        duration = float(value)
    except OverflowError:
        return None
    return duration if math.isfinite(duration) and duration >= 0 else None


def _count(record: logging.LogRecord, field: str) -> str:
    value = record.__dict__.get(field)
    return str(value) if type(value) is int and 0 <= value <= sys.maxsize else "?"


class ManagedStatusFilter(logging.Filter):
    """Keep only managed status events and warnings or errors."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= logging.WARNING:
            return True
        if record.levelno != logging.INFO:
            return False
        if record.msg == "masking progress":
            return True
        duration = _duration(record, "mask_ms")
        return record.msg == "masked" and duration is not None and duration >= _SLOW_MASK_MS


class ManagedStatusFormatter(logging.Formatter):
    """Render allowlisted numeric status fields; retain JSON for warnings."""

    def __init__(self) -> None:
        super().__init__()
        self._json = JsonFormatter()

    def format(self, record: logging.LogRecord) -> str:
        if record.levelno >= logging.WARNING:
            return self._json.format(record)
        progress = record.msg == "masking progress"
        duration = _duration(record, "elapsed_ms" if progress else "mask_ms")
        seconds = f"{duration / 1000:.1f}" if duration is not None else "?"
        checked = _count(record, "texts_checked")
        cached = _count(record, "cached_texts")
        if progress:
            return f"pii-guard: Проверка контекста — {seconds} с; проверено полей: {checked}, из кэша: {cached}"
        return f"pii-guard: Контекст проверен за {seconds} с; полей: {checked}, из кэша: {cached}. Ожидаю ответ модели."


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update({k: v for k, v in record.__dict__.items() if k not in _STANDARD})
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup(debug: bool = False) -> None:
    level = "DEBUG" if debug else os.environ.get("PII_GUARD_LOG_LEVEL", "INFO").upper()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    if os.environ.get("PII_GUARD_MANAGED_STATUS") == "1":
        handler.addFilter(ManagedStatusFilter())
        handler.setFormatter(ManagedStatusFormatter())
    root = logging.getLogger("pii_guard")
    root.handlers[:] = [handler]
    root.setLevel(level)
    root.propagate = False
