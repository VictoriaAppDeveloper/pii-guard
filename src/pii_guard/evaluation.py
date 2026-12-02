"""Quality evaluation on labelled cases: leaks (PII left visible) and over-masking.

Case file: JSON Lines, one object per case:
  {"id": "...", "lang": "ru", "text": "...",
   "pii": [{"label": "PERSON", "text": "..."}],   # must end up masked
   "keep": ["Berlin", "Python 3.13"]}             # must stay readable
A PII item counts as masked only when every occurrence and non-space character is covered: even
a visible case ending ("[PERSON_x]а") is reported, because partial masks hint at bugs.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pii_guard.detectors.llm import LlmDetector
from pii_guard.engine.pipeline import Pipeline
from pii_guard.service import mask_all, resolve
from pii_guard.types import Decision


class CaseFileError(ValueError):
    """The case file is malformed or a labelled fragment is missing from its text."""


@dataclass(frozen=True, slots=True)
class Case:
    id: str
    text: str
    pii: tuple[tuple[str, str], ...]
    keep: tuple[str, ...]


@dataclass(slots=True)
class Report:
    cases: int = 0
    seconds: float = 0.0
    found: Counter[str] = field(default_factory=Counter)
    total: Counter[str] = field(default_factory=Counter)
    leaks: list[tuple[str, str, str]] = field(default_factory=list)  # case, label, text
    overmasked: list[tuple[str, str]] = field(default_factory=list)  # case, text
    unlocated: list[tuple[str, str]] = field(default_factory=list)  # case, model quote not in text
    keep_total: int = 0

    @property
    def recall(self) -> float:
        return sum(self.found.values()) / max(1, sum(self.total.values()))

    @property
    def keep_rate(self) -> float:
        return 1 - len(self.overmasked) / max(1, self.keep_total)


def load_cases(path: Path) -> list[Case]:
    cases: list[Case] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw: dict[str, Any] = json.loads(line)
            case = Case(
                str(raw["id"]),
                str(raw["text"]),
                tuple((str(p["label"]), str(p["text"])) for p in raw.get("pii", [])),
                tuple(str(k) for k in raw.get("keep", [])),
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise CaseFileError(f"{path}:{number}: {exc}") from exc
        for fragment in [t for _, t in case.pii] + list(case.keep):
            if fragment not in case.text:
                raise CaseFileError(f"{path}:{number}: {fragment!r} is not in the text of {case.id}")
        cases.append(case)
    return cases


def _covered(text: str, start: int, end: int, masked: set[int]) -> bool:
    return all(i in masked for i in range(start, end) if not text[i].isspace())


def _touched(start: int, end: int, masked: set[int]) -> bool:
    return any(i in masked for i in range(start, end))


def evaluate(pipeline: Pipeline, cases: list[Case]) -> Report:
    """Runs the default (fail-closed) policy: review findings count as masked."""
    report = Report()
    current = [""]
    for detector in pipeline.detectors:
        if isinstance(detector, LlmDetector):
            detector.on_unlocated = lambda quote: report.unlocated.append((current[0], quote))
    for case in cases:
        current[0] = case.id
        started = time.monotonic()
        findings = resolve(pipeline.analyze(case.text).findings, case.text, mask_all)
        report.seconds += time.monotonic() - started
        report.cases += 1
        masked = {i for f in findings if f.decision is Decision.MASK for i in range(f.start, f.end)}
        for label, fragment in case.pii:
            report.total[label] += 1
            occurrences = re.finditer(f"(?={re.escape(fragment)})", case.text)
            if all(_covered(case.text, m.start(), m.start() + len(fragment), masked) for m in occurrences):
                report.found[label] += 1
            else:
                report.leaks.append((case.id, label, fragment))
        for fragment in case.keep:
            report.keep_total += 1
            occurrences = re.finditer(f"(?={re.escape(fragment)})", case.text)
            if any(_touched(m.start(), m.start() + len(fragment), masked) for m in occurrences):
                report.overmasked.append((case.id, fragment))
    return report


def render(report: Report) -> str:
    lines = [
        f"cases: {report.cases}, detection time: {report.seconds:.1f}s "
        f"({report.seconds / max(1, report.cases):.2f}s per case)",
        "",
    ]
    lines.append(f"{'label':<10} {'masked':>7} {'total':>6} {'recall':>7}")
    for label in sorted(report.total):
        found, total = report.found[label], report.total[label]
        lines.append(f"{label:<10} {found:>7} {total:>6} {found / total:>7.0%}")
    lines.append(f"{'ALL':<10} {sum(report.found.values()):>7} {sum(report.total.values()):>6} {report.recall:>7.0%}")
    lines.append(
        f"\nkept readable: {report.keep_total - len(report.overmasked)}/{report.keep_total} ({report.keep_rate:.0%})"
    )
    if report.leaks:
        lines.append("\nLEAKS (PII left visible):")
        lines.extend(f"  {cid:<18} {label:<10} {text!r}" for cid, label, text in report.leaks)
    if report.overmasked:
        lines.append("\nOVER-MASKED (should stay readable):")
        lines.extend(f"  {cid:<18} {text!r}" for cid, text in report.overmasked)
    if report.unlocated:
        lines.append("\nMODEL QUOTES NOT FOUND IN TEXT (dropped as hallucinations):")
        lines.extend(f"  {cid:<18} {quote!r}" for cid, quote in report.unlocated)
    return "\n".join(lines) + "\n"
