"""Frozen experimental baseline protection plus a shared-model sensitive overlay."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pii_guard.benchmark_schema import SENSITIVE_DESCRIPTIONS, schema_metadata
from pii_guard.config import Settings
from pii_guard.detectors.base import Detector
from pii_guard.detectors.credential_prose import DeclaredCredentialDetector
from pii_guard.detectors.ner import NerDetector
from pii_guard.detectors.regex import RegexDetector
from pii_guard.engine.pipeline import Pipeline
from pii_guard.service import mask_all, resolve
from pii_guard.types import Decision, Label, Span

COMPOSITION = "dual-sensitive-v1"


def composition_metadata(regex_enabled: bool) -> dict[str, Any]:
    """Describe the two actual inference schemas, rather than their union."""
    sensitive = {
        "schema_name": "sensitive-only-v1",
        "schema": list(SENSITIVE_DESCRIPTIONS),
        "label_map": dict.fromkeys(SENSITIVE_DESCRIPTIONS, Label.OTHER.value),
        "schema_descriptions": dict(SENSITIVE_DESCRIPTIONS),
    }
    encoded = json.dumps(sensitive, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return {
        "composition": COMPOSITION,
        "shared_model": True,
        "base_model_allocations": 1,
        "adapter_attachments": 1,
        "state_serialization": "one lock covers load, disable/base, restore, adapted inference and baseline freeze",
        "baseline_frozen_before_overlay": True,
        "name_completion": (
            "split first/middle/last or first with adjacent surname; "
            "after original base merge/decision/propagation freeze"
        ),
        "baseline_regex_enabled": regex_enabled,
        "declared_credentials_enabled": regex_enabled,
        "declared_credentials_policy": "freeze declared credential repeats after original baseline, before overlays",
        "stages": {
            "base": {**schema_metadata("production"), "adapter_enabled": False},
            "sensitive": {
                **sensitive,
                "schema_sha256": hashlib.sha256(encoded).hexdigest(),
                "adapter_enabled": True,
            },
        },
    }


@dataclass
class _Precomputed:
    spans: list[Span]
    name: str = "ner"

    def detect(self, text: str) -> list[Span]:
        return self.spans


class DualSensitiveDetector(NerDetector):
    """Protect baseline propagation before adding four adapted OTHER entity types.

    Only the inherited loader allocates a base model and attaches its adapter.
    The second extractor owns schema/parser state only and never loads a model.
    Trace storage is overwritten per detection, bounded to the latest input.
    """

    def __init__(self, model_name: str, min_score: float, *, adapter_dir: Path, regex_enabled: bool = True) -> None:
        super().__init__(model_name, min_score, adapter_dir=adapter_dir)
        self._sensitive = NerDetector(
            model_name,
            min_score,
            label_map=dict.fromkeys(SENSITIVE_DESCRIPTIONS, Label.OTHER),
            entity_descriptions=SENSITIVE_DESCRIPTIONS,
        )
        self._regex_enabled = regex_enabled
        self._credentials = DeclaredCredentialDetector()
        self.last_trace: dict[str, Any] = {}

    def detect(self, text: str) -> list[Span]:
        with self._lock:
            self.last_trace = {}
            model = self._load()
            started = time.perf_counter()
            with model.disable_adapter():
                base = self._extract(text, model)
            base_seconds = time.perf_counter() - started
            started = time.perf_counter()
            detectors: list[Detector] = [_Precomputed(base)]
            if self._regex_enabled:
                detectors.insert(0, RegexDetector())
            baseline = Pipeline(Settings(review_threshold=self._min_score, cache_size=0), detectors=detectors)
            findings = [
                f for f in resolve(baseline.analyze(text).findings, text, mask_all) if f.decision is Decision.MASK
            ]
            protected = [Span(f.start, f.end, f.label, f.score, self.name, f.reason) for f in findings]
            completions = self._bridge_split_names(text, base)
            credentials: list[Span] = []
            if self._regex_enabled:
                # Freeze their own repeats before a wider neural span can swallow a literal.
                declared = Pipeline(
                    Settings(review_threshold=self._min_score, cache_size=0),
                    detectors=[_Precomputed(self._credentials.detect(text))],
                )
                credentials = [
                    Span(f.start, f.end, f.label, f.score, self._credentials.name, f.reason)
                    for f in resolve(declared.analyze(text).findings, text, mask_all)
                    if f.decision is Decision.MASK
                ]
            freeze_seconds = time.perf_counter() - started
            started = time.perf_counter()
            sensitive = self._sensitive._extract(text, model)
            self.last_trace = {
                "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "stage_seconds": {
                    "base": base_seconds,
                    "baseline_freeze": freeze_seconds,
                    "sensitive": time.perf_counter() - started,
                },
                "baseline_protected_findings": [
                    {
                        "start": f.start,
                        "end": f.end,
                        "label": f.label.value,
                        "score": f.score,
                        "sources": sorted(f.sources),
                        "reason": f.reason,
                        "text": f.text,
                    }
                    for f in findings
                ],
                "declared_credential_findings": len(credentials),
            }
            return protected + completions + credentials + sensitive
