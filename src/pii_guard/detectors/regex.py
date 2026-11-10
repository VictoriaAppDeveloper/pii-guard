"""Rule-based detector: regex patterns with checksums, context keywords and phone parsing."""

from __future__ import annotations

import re

import phonenumbers

from pii_guard.detectors.patterns import DOUBTFUL, PATTERNS, STRONG, Pattern
from pii_guard.detectors.validators import digits
from pii_guard.types import Label, Span

CONTEXT_WINDOW = 32
PHONE_MIN_DIGITS = 9
PHONE_MAX_DIGITS = 15
PHONE_CANDIDATE = re.compile(r"(?<![\w+])(?:\+|00)?\(?\d[\d ().-]{6,20}\d(?![\w])")
# A candidate containing a date ("2026-11-10 12") is a timestamp, not a phone.
DATE_INSIDE = re.compile(r"\d{4}[./-]\d{1,2}[./-]\d{1,2}|\d{1,2}[./-]\d{1,2}[./-]\d{4}")
# Regions tried for numbers written without a country code.
PHONE_REGIONS = ("RU", "UA", "KZ", "BY", "DE", "FR", "GB", "US", "ES", "IT", "NL", "PL")


class RegexDetector:
    """Deterministic, offline and fast; covers structured identifiers in any language."""

    name = "regex"

    def __init__(self, patterns: tuple[Pattern, ...] = PATTERNS) -> None:
        self._patterns = patterns

    def detect(self, text: str) -> list[Span]:
        spans = [span for p in self._patterns for span in self._run(p, text)]
        spans.extend(self._phones(text))
        return spans

    def _run(self, p: Pattern, text: str) -> list[Span]:
        found: list[Span] = []
        lowered = text.lower()
        for match in p.regex.finditer(text):
            value = match.group(p.group)
            if not value or (p.validator is not None and not p.validator(value)):
                continue
            score = p.score
            if p.context and self._has_context(lowered, match.start(), p.context):
                score = max(score, p.context_score)
            if score > 0:
                found.append(Span(match.start(p.group), match.end(p.group), p.label, score, self.name, p.name))
        return found

    @staticmethod
    def _has_context(lowered: str, start: int, keywords: tuple[str, ...]) -> bool:
        window = lowered[max(0, start - CONTEXT_WINDOW) : start]
        return any(k in window for k in keywords)

    def _phones(self, text: str) -> list[Span]:
        found: list[Span] = []
        for match in PHONE_CANDIDATE.finditer(text):
            raw = match.group(0)
            count = len(digits(raw))
            if not PHONE_MIN_DIGITS <= count <= PHONE_MAX_DIGITS or DATE_INSIDE.search(raw):
                continue
            score = self._phone_score(raw)
            if score > 0:
                found.append(Span(match.start(), match.end(), Label.PHONE, score, self.name, "phone"))
        return found

    @staticmethod
    def _phone_score(raw: str) -> float:
        international = raw.startswith(("+", "00"))
        regions = (None,) if international else PHONE_REGIONS
        candidate = "+" + raw[2:] if raw.startswith("00") else raw
        for region in regions:
            try:
                parsed = phonenumbers.parse(candidate, region)
            except phonenumbers.NumberParseException:
                continue
            if phonenumbers.is_valid_number(parsed):
                return STRONG if international or _has_separators(raw) else DOUBTFUL
        return DOUBTFUL if international else 0.0


def _has_separators(raw: str) -> bool:
    """Formatted numbers (`8 (912) 345-67-89`) look like phones; bare digit runs may be IDs."""
    return any(ch in raw for ch in " ()-.")
