"""Merge overlapping spans from several detectors and spread decisions to repeats."""

from __future__ import annotations

import re

from pii_guard.types import Decision, Finding, Span

MIN_PROPAGATE_LENGTH = 3


def merge(spans: list[Span], text: str) -> list[Finding]:
    """Overlapping spans become one finding covering their union with the best score.

    A union is the safe choice: if NER sees "Ivan" and the LLM sees "Ivan Petrov",
    masking only "Ivan" would leak the surname.
    """
    findings: list[Finding] = []
    for span in sorted(spans, key=lambda s: (s.start, -s.end)):
        last = findings[-1] if findings else None
        if last is not None and span.start < last.end:
            last.end = max(last.end, span.end)
            last.sources.add(span.source)
            if span.score > last.score:
                last.score, last.label, last.reason = span.score, span.label, span.reason
            continue
        findings.append(
            Finding(span.start, span.end, span.label, span.score, "", Decision.IGNORE, {span.source}, span.reason)
        )
    for finding in findings:
        finding.text = text[finding.start : finding.end]
    return findings


_STRENGTH = {Decision.IGNORE: 0, Decision.REVIEW: 1, Decision.MASK: 2}


def combine(findings: list[Finding], text: str) -> list[Finding]:
    """Union overlapping findings from different passes; the strongest decision wins."""
    result: list[Finding] = []
    for f in sorted(findings, key=lambda f: (f.start, -f.end)):
        last = result[-1] if result else None
        if last is None or f.start >= last.end:
            result.append(Finding(f.start, f.end, f.label, f.score, f.text, f.decision, set(f.sources), f.reason))
            continue
        last.end = max(last.end, f.end)
        last.sources |= f.sources
        if _STRENGTH[f.decision] > _STRENGTH[last.decision]:
            last.decision = f.decision
        if f.score > last.score:
            last.score, last.label, last.reason = f.score, f.label, f.reason
        last.text = text[last.start : last.end]
    return result


def propagate(findings: list[Finding], text: str) -> list[Finding]:
    """Detectors miss repeats of a value they already found; apply the decision everywhere."""
    decided = [f for f in findings if f.decision is not Decision.IGNORE]
    taken = [(f.start, f.end) for f in findings]
    extra: list[Finding] = []
    seen: set[str] = set()
    for f in sorted(decided, key=lambda f: -f.score):
        if len(f.text) < MIN_PROPAGATE_LENGTH or f.text in seen:
            continue
        seen.add(f.text)
        for m in re.finditer(rf"(?<!\w){re.escape(f.text)}(?!\w)", text):
            if any(m.start() < end and start < m.end() for start, end in taken):
                continue
            taken.append((m.start(), m.end()))
            extra.append(
                Finding(m.start(), m.end(), f.label, f.score, f.text, f.decision, {*f.sources, "propagated"}, f.reason)
            )
    return sorted(findings + extra, key=lambda f: f.start)
