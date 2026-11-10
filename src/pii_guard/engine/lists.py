"""User-maintained term lists.

Allowlist: terms that are never masked (your company name, public product names).
Denylist: terms that are always masked (your own name, a client's nickname). Format:
one term per line, optional `LABEL:` prefix (e.g. `PERSON:Vasya`), `#` for comments.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from pii_guard.types import Label, Span

MIN_TERM_LENGTH = 2


def _read_lines(path: Path | None) -> list[str]:
    if path is None or not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]


def _split_label(line: str) -> tuple[Label, str]:
    head, sep, tail = line.partition(":")
    if sep and head.strip().upper() in Label.__members__:
        return Label(head.strip().upper()), tail.strip()
    return Label.OTHER, line


@dataclass(frozen=True, slots=True)
class TermLists:
    allow: frozenset[str] = frozenset()
    deny: tuple[tuple[Label, re.Pattern[str]], ...] = field(default=())

    @classmethod
    def load(cls, allow_path: Path | None, deny_path: Path | None) -> TermLists:
        allow = frozenset(t.casefold() for t in _read_lines(allow_path) if len(t) >= MIN_TERM_LENGTH)
        deny: list[tuple[Label, re.Pattern[str]]] = []
        for line in _read_lines(deny_path):
            label, term = _split_label(line)
            if len(term) >= MIN_TERM_LENGTH:
                deny.append((label, re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)))
        return cls(allow, tuple(deny))

    def is_allowed(self, fragment: str) -> bool:
        return fragment.strip().casefold() in self.allow

    def deny_spans(self, text: str) -> list[Span]:
        return [
            Span(m.start(), m.end(), label, 1.0, "denylist", "denylist")
            for label, regex in self.deny
            for m in regex.finditer(text)
        ]
