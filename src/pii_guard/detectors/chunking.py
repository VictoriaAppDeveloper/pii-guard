"""Split long text into overlapping windows for models with a limited context."""

from __future__ import annotations

from collections.abc import Iterator

from pii_guard.types import Span


def chunks(text: str, size: int, overlap: int) -> Iterator[tuple[int, str]]:
    """Yield (offset, chunk). Cuts at whitespace when possible so words stay whole."""
    if size <= overlap:
        raise ValueError("chunk size must exceed overlap")
    start = 0
    length = len(text)
    while start < length:
        end = min(start + size, length)
        if end < length:
            cut = text.rfind(" ", start + overlap + 1, end)
            cut = max(cut, text.rfind("\n", start + overlap + 1, end))
            if cut > start:
                end = cut
        yield start, text[start:end]
        if end >= length:
            break
        start = end - overlap


def shift(spans: list[Span], offset: int) -> list[Span]:
    """Move chunk-relative spans to absolute positions."""
    if offset == 0:
        return spans
    return [Span(s.start + offset, s.end + offset, s.label, s.score, s.source, s.reason) for s in spans]


def locate(chunk: str, fragment: str, hint: int | None = None) -> list[tuple[int, int]]:
    """Positions of `fragment` in `chunk`; prefers `hint` when the model returned offsets."""
    if not fragment.strip():
        return []
    if hint is not None and chunk[hint : hint + len(fragment)] == fragment:
        return [(hint, hint + len(fragment))]
    found: list[tuple[int, int]] = []
    pos = chunk.find(fragment)
    while pos != -1:
        found.append((pos, pos + len(fragment)))
        pos = chunk.find(fragment, pos + len(fragment))
    return found
