"""High-level masking of text and documents with an optional manual-review step."""

from __future__ import annotations

import csv
import io
from collections.abc import Callable
from dataclasses import dataclass, replace

from pii_guard.documents import tables
from pii_guard.documents.extract import Document, Rows
from pii_guard.engine.merge import combine
from pii_guard.engine.pipeline import Pipeline
from pii_guard.types import Decision, Finding
from pii_guard.vault import Vault

REVIEWED = "reviewed"  # source tag for findings that went through review

# Receives the review findings and the full text; returns the indexes to mask.
Reviewer = Callable[[list[Finding], str], set[int]]


def mask_all(review: list[Finding], text: str) -> set[int]:
    """Fail-closed default: every doubtful case is masked."""
    return set(range(len(review)))


@dataclass(slots=True)
class MaskResult:
    text: str
    findings: list[Finding]
    degraded: list[str]


def resolve(findings: list[Finding], text: str, reviewer: Reviewer) -> list[Finding]:
    """Turn REVIEW into MASK/IGNORE. Returns copies: pipeline results are cached and shared."""
    review = [f for f in findings if f.decision is Decision.REVIEW]
    approved = reviewer(review, text) if review else set()
    approved_ids = {id(review[i]) for i in approved if 0 <= i < len(review)}
    resolved: list[Finding] = []
    for f in findings:
        if f.decision is Decision.REVIEW:
            decision = Decision.MASK if id(f) in approved_ids else Decision.IGNORE
            resolved.append(replace(f, decision=decision, sources={*f.sources, REVIEWED}))
        else:
            resolved.append(f)
    return resolved


def mask_text(pipeline: Pipeline, vault: Vault, text: str, reviewer: Reviewer = mask_all) -> MaskResult:
    analysis = pipeline.analyze(text)
    findings = resolve(analysis.findings, text, reviewer)
    return MaskResult(vault.mask(text, findings, include_review=False), findings, analysis.degraded)


def mask_rows(pipeline: Pipeline, vault: Vault, rows: Rows, reviewer: Reviewer = mask_all) -> tuple[Rows, MaskResult]:
    text = tables.serialize(rows)
    analysis = pipeline.analyze(text)
    hints = tables.column_hints(rows[0]) if rows else {}
    found = analysis.findings + tables.header_findings(text, hints, pipeline.decide)
    findings = tables.split_on_cells(combine(found, text), text)
    findings = resolve(findings, text, reviewer)
    masked = vault.mask(text, findings, include_review=False)
    return tables.deserialize(masked), MaskResult(masked, findings, analysis.degraded)


def mask_document(pipeline: Pipeline, vault: Vault, doc: Document, reviewer: Reviewer = mask_all) -> MaskResult:
    """Free text stays text; each sheet becomes CSV under a `### Sheet:` heading."""
    if not doc.is_table:
        return mask_text(pipeline, vault, doc.text, reviewer)
    parts: list[str] = []
    findings: list[Finding] = []
    degraded: set[str] = set()
    for name, rows in doc.sheets.items():
        masked_rows, result = mask_rows(pipeline, vault, rows, reviewer)
        findings.extend(result.findings)
        degraded.update(result.degraded)
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerows(masked_rows)
        if len(doc.sheets) > 1:
            title = mask_text(pipeline, vault, name, reviewer)
            findings.extend(title.findings)
            degraded.update(title.degraded)
            parts.append(f"### Sheet: {title.text}\n{buf.getvalue()}")
        else:
            parts.append(buf.getvalue())
    return MaskResult("\n".join(parts), findings, sorted(degraded))
