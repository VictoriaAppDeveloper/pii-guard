"""Rule-based detector: regex patterns with checksums, context keywords and phone parsing."""

from __future__ import annotations

import base64
import binascii
import re

import phonenumbers

from pii_guard.detectors.fields import fields
from pii_guard.detectors.normalization import normalize
from pii_guard.detectors.patterns import CERTAIN, DOUBTFUL, PATTERNS, STRONG, Pattern
from pii_guard.detectors.validators import digits, iban
from pii_guard.types import Label, Span

CONTEXT_WINDOW = 64
PHONE_MIN_DIGITS = 9
PHONE_MAX_DIGITS = 15
PHONE_CANDIDATE = re.compile(r"(?<![\w+])(?:\+|00)?\(?\d[\d ().-]{6,20}\d(?![\w])")
EXTENSION = re.compile(r"(?i)\s*(?:ext\.?|extension|доб\.?|x)\s*\d{1,8}\b")
# Country lengths from SWIFT IBAN Registry, release 103 (September 2026).
# Unknown countries retain mod-97 detection; this is a detector, not account validation.
IBAN_LENGTHS = {
    "DE": 22,
    "GB": 22,
    "FR": 27,
    "ES": 24,
    "IT": 27,
    "PL": 28,
    "NL": 18,
    "BE": 16,
    "AT": 20,
    "CH": 21,
    "NO": 15,
    "SE": 24,
    "FI": 18,
    "DK": 18,
    "PT": 25,
    "CZ": 24,
    "IE": 22,
    "UA": 29,
    "BY": 28,
    "RU": 33,
}
IBAN_CANDIDATE = re.compile(r"(?i)(?<!\w)[A-Z]{2}\d{2}(?:[ \t\n]?[A-Z0-9]){11,30}")
BASE64 = re.compile(r"(?<![\w+/-])[A-Za-z0-9+/_-]{16,4096}={0,2}(?![\w+/=-])")
NON_PRIVATE = re.compile(r"(?i)\b(?:version|версия|build|sku|артикул)\s*[:=#]?\s*$")
ID_FIELD = re.compile(r"(?i)\b(?:pesel|ssn|dni|nie|steuer[- ]?id|инн|снилс|national insurance)\s*[:=]?\s*$")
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
        view = normalize(text)
        spans = [view.restore(s) for s in self._detect(view.text)]
        if any(marker in text for marker in ("%", "&", "\\u")):
            decoded = normalize(text, escapes=True)
            if decoded.text != view.text:
                spans.extend(decoded.restore(s) for s in self._detect(decoded.text))
        for match in BASE64.finditer(text):
            raw = match.group()
            try:
                value = base64.b64decode(raw + "=" * (-len(raw) % 4), altchars=b"-_", validate=True).decode("utf-8")
            except (ValueError, UnicodeError, binascii.Error):
                continue
            if not all(c.isprintable() or c in "\r\n\t" for c in value):
                continue
            decoded_spans = self._detect(normalize(value).text)
            if any(s.score >= STRONG for s in decoded_spans):
                label = max(decoded_spans, key=lambda s: s.score).label
                spans.append(Span(match.start(), match.end(), label, STRONG, self.name, "base64 encoded identifier"))
        return list(dict.fromkeys(spans))

    def _detect(self, text: str) -> list[Span]:
        spans = [span for p in self._patterns for span in self._run(p, text)]
        spans.extend(self._phones(text))
        spans.extend(self._ibans(text))
        spans.extend(fields(text))
        return [
            s
            for s in spans
            if s.label not in {Label.GOV_ID, Label.PHONE, Label.IP}
            or not NON_PRIVATE.search(text[max(0, s.start - CONTEXT_WINDOW) : s.start])
        ]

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
        return any(
            re.search(
                r"(?<!\w)"
                + re.escape(k)
                + (r"(?!\w)" if k not in {"водительск", "driver licen", "driving licen"} else ""),
                window,
            )
            for k in keywords
        )

    def _ibans(self, text: str) -> list[Span]:
        found: list[Span] = []
        pos = 0
        while match := IBAN_CANDIDATE.search(text, pos):
            # A greedy candidate may include the next IBAN's prefix. Resume from
            # the recognized value, not the end of that unvalidated candidate.
            pos = match.start() + 4
            raw = match.group()
            length = IBAN_LENGTHS.get(raw[:2].upper())
            for end in range(len(raw), 14, -1):
                value = raw[:end]
                if not value[-1].isalnum() or (end < len(raw) and raw[end].isalnum()):
                    continue
                if length is not None and len("".join(value.split())) != length:
                    continue
                if iban(value):
                    found.append(Span(match.start(), match.start() + end, Label.FINANCIAL, CERTAIN, self.name, "iban"))
                    pos = match.start() + end
                    break
        return found

    def _phones(self, text: str) -> list[Span]:
        found: list[Span] = []
        for match in PHONE_CANDIDATE.finditer(text):
            raw = match.group(0)
            count = len(digits(raw))
            if (
                not PHONE_MIN_DIGITS <= count <= PHONE_MAX_DIGITS
                or len(set(digits(raw))) <= 1
                or DATE_INSIDE.search(raw)
                or ID_FIELD.search(text[max(0, match.start() - CONTEXT_WINDOW) : match.start()])
            ):
                continue
            score = self._phone_score(raw)
            if score > 0:
                extension = EXTENSION.match(text, match.end())
                end = extension.end() if extension else match.end()
                found.append(Span(match.start(), end, Label.PHONE, score, self.name, "phone"))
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
