"""Per-request masking state shared by the provider adapters."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from pii_guard.engine.pipeline import Pipeline
from pii_guard.service import mask_all, resolve
from pii_guard.types import Decision, Finding
from pii_guard.vault import Vault

PREVIEW_CHARS = 2
MAX_REPORTED = 20


class ReviewRequiredError(Exception):
    """Doubtful findings while the proxy runs in block mode."""

    def __init__(self, items: list[Finding]) -> None:
        super().__init__(f"{len(items)} doubtful fragment(s) need manual review")
        self.items = items

    def describe(self) -> list[dict[str, Any]]:
        return [
            {
                "label": f.label.value,
                "score": round(f.score, 2),
                "preview": f.text[:PREVIEW_CHARS] + "…",
                "reason": f.reason,
            }
            for f in self.items[:MAX_REPORTED]
        ]


class BinaryContentError(Exception):
    """Images/PDFs cannot be inspected; refused unless explicitly allowed."""


class MaskSession:
    """Masks every text field of one request; the vault then unmasks the response."""

    def __init__(self, pipeline: Pipeline, vault: Vault, block_on_review: bool, allow_binary: bool) -> None:
        self.pipeline = pipeline
        self.vault = vault
        self._block = block_on_review
        self._allow_binary = allow_binary
        self._review: list[Finding] = []
        self.labels: Counter[str] = Counter()
        self.degraded: set[str] = set()

    def text(self, value: str) -> str:
        analysis = self.pipeline.analyze(value)
        self.degraded.update(analysis.degraded)
        if self._block:
            self._review.extend(analysis.review)
        findings = resolve(analysis.findings, value, mask_all)
        self.labels.update(f.label.value for f in findings if f.decision is Decision.MASK)
        return self.vault.mask(value, findings, include_review=False)

    def values(self, obj: Any) -> Any:
        """Mask string values of a JSON-like structure; keys are left as they are."""
        if isinstance(obj, str):
            return self.text(obj)
        if isinstance(obj, list):
            return [self.values(v) for v in obj]
        if isinstance(obj, dict):
            return {k: self.values(v) for k, v in obj.items()}
        return obj

    def json_string(self, raw: str) -> str:
        """Tool arguments arrive as a JSON string; mask values, keep it valid JSON."""
        try:
            parsed = json.loads(raw)
        except ValueError:
            return self.text(raw)
        return json.dumps(self.values(parsed), ensure_ascii=False)

    def binary(self, kind: str) -> None:
        if not self._allow_binary:
            raise BinaryContentError(
                f"{kind} content cannot be checked for PII; set PII_GUARD_PROXY_ALLOW_BINARY=1 to pass it through"
            )

    def finish(self) -> None:
        if self._review:
            raise ReviewRequiredError(self._review)


def unmask_values(obj: Any, vault: Vault) -> Any:
    if isinstance(obj, str):
        return vault.unmask(obj)
    if isinstance(obj, list):
        return [unmask_values(v, vault) for v in obj]
    if isinstance(obj, dict):
        return {k: unmask_values(v, vault) for k, v in obj.items()}
    return obj
