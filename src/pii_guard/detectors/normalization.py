"""Detection-only Unicode/escape normalization with exact original offsets.

Never use this representation as output or as a vault key: secrets are byte-sensitive.
"""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import unquote

from pii_guard.types import Span

ESCAPE = re.compile(r"&(?:#x[0-9a-fA-F]+|#\d+|[A-Za-z]+);|(?:%[0-9a-fA-F]{2})+|\\u[0-9a-fA-F]{4}")
DASHES = frozenset("‐‑‒–—−﹣－")


@dataclass(slots=True)
class Normalized:
    text: str
    starts: list[int]
    ends: list[int]

    def restore(self, span: Span) -> Span:
        return Span(self.starts[span.start], self.ends[span.end - 1], span.label, span.score, span.source, span.reason)


def normalize(text: str, *, escapes: bool = False) -> Normalized:
    out: list[str] = []
    starts: list[int] = []
    ends: list[int] = []

    def emit(value: str, start: int, end: int) -> None:
        for char in unicodedata.normalize("NFKC", value):
            if unicodedata.category(char) == "Cf":
                continue
            char = "-" if char in DASHES else char
            if char.isdecimal():
                char = str(unicodedata.decimal(char))
            if unicodedata.combining(char) and out:
                combined = unicodedata.normalize("NFC", out[-1] + char)
                if len(combined) == 1:
                    out[-1] = combined
                    ends[-1] = end
                    continue
            out.append(char)
            starts.append(start)
            ends.append(end)

    pos = 0
    for match in ESCAPE.finditer(text) if escapes else ():
        for i in range(pos, match.start()):
            emit(text[i], i, i + 1)
        raw = match.group()
        if raw.startswith("&"):
            value = html.unescape(raw)
        elif raw.startswith("%"):
            value = unquote(raw, errors="replace")
        else:
            value = chr(int(raw[2:], 16))
        emit(value, match.start(), match.end())
        pos = match.end()
    for i in range(pos, len(text)):
        emit(text[i], i, i + 1)
    return Normalized("".join(out), starts, ends)
