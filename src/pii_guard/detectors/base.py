"""Detector interface."""

from __future__ import annotations

from typing import Protocol

from pii_guard.types import Span


class DetectorError(RuntimeError):
    """A detector could not run (model missing, backend unreachable)."""


class Detector(Protocol):
    """Finds PII spans in text. Implementations must be safe to call from worker threads.

    A detector may set `redacted_input = True` to receive the text with already-certain
    findings replaced by `[LABEL]` tags; its spans are mapped back by the pipeline.
    """

    name: str

    def detect(self, text: str) -> list[Span]: ...
