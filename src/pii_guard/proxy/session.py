"""Per-request masking state shared by the provider adapters."""

from __future__ import annotations

import json
import threading
from collections import Counter
from typing import Any

from pii_guard.engine.pipeline import Pipeline
from pii_guard.proxy.structured import (
    SCHEMA_FIELDS,
    SCHEMA_LINKS,
    SCHEMA_MAPS,
    SCHEMA_REFERENCES,
    SPECIFICATION_FIELDS,
    SPECIFICATION_WRAPPERS,
    field_label,
)
from pii_guard.service import mask_all, resolve
from pii_guard.types import Decision, Finding, Label
from pii_guard.vault import Vault

MAX_REPORTED = 20
# Appended to the system prompt of requests that contain placeholders (PII_GUARD_PROXY_HINT=1).
PLACEHOLDER_HINT = (
    "Some values in this conversation are shown as tokens like [PERSON_3f9a1c2b4d5e6f70] or [GOV_ID_...]. "
    "They stand for real values that are restored for the user automatically. Treat each token as the "
    "ordinary value it replaces: do not mention masking, redaction or placeholders, and do not refuse "
    "or ask for the real value because of them. Copy a token exactly and completely, with brackets, "
    "whenever you need to refer to it."
)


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
            }
            for f in self.items[:MAX_REPORTED]
        ]


class BinaryContentError(Exception):
    """Images/PDFs cannot be inspected; refused unless explicitly allowed."""


class InvalidRequestError(ValueError):
    """Malformed provider payload; never forward a partially inspected request."""


class UnsupportedContentError(ValueError):
    """Content cannot be safely inspected or rewritten by this adapter."""


def object_list(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise InvalidRequestError("Expected an array of objects")
    return value


def object_value(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise InvalidRequestError("Expected an object")
    return value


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
        self._stats = {"texts_checked": 0, "cached_texts": 0, "text_chars": 0}
        self._stats_lock = threading.Lock()

    @property
    def stats(self) -> dict[str, int]:
        """Return content-free counters safe for progress reports from another thread."""
        with self._stats_lock:
            return dict(self._stats)

    def text(self, value: Any) -> str:
        if not isinstance(value, str):
            raise InvalidRequestError("Expected a text string")
        analysis = self.pipeline.analyze(value)
        with self._stats_lock:
            self._stats["texts_checked"] += 1
            self._stats["cached_texts"] += int(analysis.cache_hit)
            self._stats["text_chars"] += len(value)
        self.degraded.update(analysis.degraded)
        if self._block:
            self._review.extend(analysis.review)
        findings = resolve(analysis.findings, value, mask_all)
        self.labels.update(f.label.value for f in findings if f.decision is Decision.MASK)
        return self.vault.mask(value, findings, include_review=False)

    def values(self, obj: Any, label: Label | None = None) -> Any:
        """Mask data with explicit field context; never coerce ordinary scalar types."""
        if isinstance(obj, str):
            if label is not None and obj:
                self.labels[label.value] += 1
                return self.vault.placeholder(obj, label.value)
            return self.text(obj)
        if isinstance(obj, list):
            return [self.values(v, label) for v in obj]
        if isinstance(obj, dict):
            result = {}
            for key, value in obj.items():
                if not isinstance(key, str):
                    raise InvalidRequestError("Expected string object keys")
                result[self.text(key)] = self.values(value, label or field_label(key))
            return result
        if label is not None and isinstance(obj, (int, float)) and not isinstance(obj, bool):
            # A string token would violate numeric tool schemas, and existing
            # stream restoration cannot restore its original JSON scalar type.
            raise UnsupportedContentError("Sensitive numeric fields cannot be safely represented upstream")
        return obj

    def specifications(self, obj: Any) -> Any:
        """Inspect protocol tool/format declarations separately from user data."""
        if isinstance(obj, list):
            return [self.specifications(value) for value in obj]
        if not isinstance(obj, dict):
            return self.values(obj)
        result = {}
        for key, value in obj.items():
            if key in SCHEMA_FIELDS:
                result[self.text(key)] = self._schema(value)
            elif key in SPECIFICATION_WRAPPERS:
                result[self.text(key)] = self.specifications(value)
            else:
                result[self.text(key)] = self.values(value, field_label(key))
        return result

    def _schema(self, obj: Any, label: Label | None = None) -> Any:
        """Inspect schema prose/data while keeping property and enum references stable."""
        if isinstance(obj, list):
            return [self._schema(value, label) for value in obj]
        if not isinstance(obj, dict):
            return self.values(obj, label)
        if label is not None and obj.keys() & SCHEMA_LINKS:
            # A shared definition may contain defaults/examples that need this
            # property's privacy context. Do not forward it without resolving it.
            raise UnsupportedContentError("Sensitive referenced schemas cannot be safely inspected")
        if not obj.keys() & (SCHEMA_REFERENCES | SCHEMA_MAPS | {"items", "allOf", "anyOf", "oneOf", "not"}):
            return self.values(obj, label)
        result = {}
        for key, value in obj.items():
            if key in {"enum", "const", "default", "examples", "example"}:
                result[key] = self.values(value, label)
            elif key in SCHEMA_REFERENCES:
                result[key] = self._schema_references(value)
            elif key in SCHEMA_MAPS:
                mapping = object_value(value)
                result[key] = {}
                for name, schema in mapping.items():
                    result[key][self.text(name)] = (
                        self._schema_references(schema)
                        if key == "dependencies" and isinstance(schema, list)
                        else self._schema(schema, (label or field_label(name)) if key == "properties" else None)
                    )
            elif isinstance(value, (dict, list)):
                result[key] = self._schema(value, label or field_label(key))
            else:
                result[key] = self.values(value, field_label(key))
        return result

    def _schema_references(self, obj: Any) -> Any:
        """Scan schema names/references without treating names as user-data fields."""
        if isinstance(obj, str):
            return self.text(obj)
        if isinstance(obj, list):
            return [self._schema_references(value) for value in obj]
        if isinstance(obj, dict):
            return {self.text(key): self._schema_references(value) for key, value in obj.items()}
        return obj

    def fields(self, obj: dict[str, Any], handled: set[str]) -> None:
        """Inspect remaining request fields, preserving protocol field names."""
        for key in obj.keys() - handled:
            if key in SCHEMA_FIELDS:
                obj[key] = self._schema(obj[key])
            elif key in SPECIFICATION_FIELDS:
                obj[key] = self.specifications(obj[key])
            else:
                obj[key] = self.values(obj[key], field_label(key))

    def signed_text(self, value: str) -> None:
        """Signed plaintext cannot be changed: refuse it if masking is needed."""
        if self.text(value) != value:
            raise UnsupportedContentError("Signed content contains PII; start a new conversation through the proxy")

    def json_string(self, raw: str) -> str:
        """Tool arguments arrive as a JSON string; mask values, keep it valid JSON."""
        try:
            parsed = json.loads(raw)
        except ValueError:
            raise InvalidRequestError("Expected valid JSON function arguments") from None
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
        return {vault.unmask(k): unmask_values(v, vault) for k, v in obj.items()}
    return obj
