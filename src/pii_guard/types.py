"""Shared types for detection, decisions and masking."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Label(StrEnum):
    """Canonical PII categories; every detector maps its own labels onto these."""

    PERSON = "PERSON"
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    ADDRESS = "ADDRESS"
    GOV_ID = "GOV_ID"
    FINANCIAL = "FINANCIAL"
    IP = "IP"
    USERNAME = "USERNAME"
    SECRET = "SECRET"  # noqa: S105 - a category name, not a credential
    DATE = "DATE"
    PATH = "PATH"
    OTHER = "OTHER"


class Decision(StrEnum):
    """What the pipeline does with a detected span."""

    MASK = "mask"
    REVIEW = "review"
    IGNORE = "ignore"


@dataclass(frozen=True, slots=True)
class Span:
    """A detected fragment of text: half-open range [start, end)."""

    start: int
    end: int
    label: Label
    score: float
    source: str
    reason: str = ""

    def overlaps(self, other: Span) -> bool:
        return self.start < other.end and other.start < self.end


@dataclass(slots=True)
class Finding:
    """A merged span with its decision; `text` is the original fragment."""

    start: int
    end: int
    label: Label
    score: float
    text: str
    decision: Decision
    sources: set[str] = field(default_factory=set)
    reason: str = ""
