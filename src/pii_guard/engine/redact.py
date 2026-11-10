"""A view of the text with already-certain findings replaced by tags such as `[EMAIL]`.

The LLM layer reads this view: it does not spend output tokens re-reporting what the
regex/NER layers have already proven, and it sees fewer real values. Spans found in the
view are mapped back to positions in the original text.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

from pii_guard.types import Span


@dataclass(frozen=True, slots=True)
class _Segment:
    view_start: int
    view_end: int
    orig_start: int
    orig_end: int
    tag: bool


@dataclass(frozen=True, slots=True)
class RedactedView:
    text: str
    segments: tuple[_Segment, ...]

    def _segment(self, pos: int) -> _Segment:
        starts = [s.view_start for s in self.segments]
        return self.segments[max(0, bisect.bisect_right(starts, pos) - 1)]

    def to_original(self, start: int, end: int) -> tuple[int, int] | None:
        """Map a view range to the original; None when it lies entirely inside one tag."""
        first = self._segment(start)
        last = self._segment(max(start, end - 1))
        if first is last and first.tag:
            return None
        orig_start = first.orig_start if first.tag else first.orig_start + (start - first.view_start)
        orig_end = last.orig_end if last.tag else last.orig_start + (end - last.view_start)
        return orig_start, orig_end

    def map_spans(self, spans: list[Span]) -> list[Span]:
        mapped: list[Span] = []
        for s in spans:
            pos = self.to_original(s.start, s.end)
            if pos is not None:
                mapped.append(Span(pos[0], pos[1], s.label, s.score, s.source, s.reason))
        return mapped


def redact(text: str, spans: list[Span], min_score: float) -> RedactedView:
    """Replace spans scoring at least `min_score` (overlaps united) with `[LABEL]` tags."""
    certain = sorted((s for s in spans if s.score >= min_score), key=lambda s: (s.start, -s.end))
    parts: list[str] = []
    segments: list[_Segment] = []
    view_pos = 0
    cursor = 0

    def add(chunk: str, orig_start: int, orig_end: int, tag: bool) -> None:
        nonlocal view_pos
        if not chunk and not tag:
            return
        segments.append(_Segment(view_pos, view_pos + len(chunk), orig_start, orig_end, tag))
        parts.append(chunk)
        view_pos += len(chunk)

    i = 0
    while i < len(certain):
        start, end, label = certain[i].start, certain[i].end, certain[i].label
        i += 1
        while i < len(certain) and certain[i].start < end:
            end = max(end, certain[i].end)
            i += 1
        if start < cursor:
            continue
        add(text[cursor:start], cursor, start, tag=False)
        add(f"[{label.value}]", start, end, tag=True)
        cursor = end
    add(text[cursor:], cursor, len(text), tag=False)
    if not segments:
        segments.append(_Segment(0, 0, 0, 0, tag=False))
    return RedactedView("".join(parts), tuple(segments))
