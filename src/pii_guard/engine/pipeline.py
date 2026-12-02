"""Detection pipeline: run detectors, apply lists, merge, decide and propagate."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field

from pii_guard.config import Settings
from pii_guard.detectors.base import Detector, DetectorError
from pii_guard.detectors.regex import RegexDetector
from pii_guard.engine.cache import LruTtlCache
from pii_guard.engine.lists import TermLists
from pii_guard.engine.merge import merge, propagate
from pii_guard.engine.redact import RedactedView, redact
from pii_guard.types import Decision, Finding, Span

log = logging.getLogger("pii_guard.pipeline")


@dataclass(slots=True)
class Analysis:
    """Findings, skipped detectors and whether this call reused a cached result."""

    findings: list[Finding]
    degraded: list[str] = field(default_factory=list)
    cache_hit: bool = False

    @property
    def review(self) -> list[Finding]:
        return [f for f in self.findings if f.decision is Decision.REVIEW]


class Pipeline:
    """Thread-safe as long as every detector is; results are cached by text hash."""

    def __init__(
        self,
        settings: Settings,
        detectors: list[Detector] | None = None,
        lists: TermLists | None = None,
    ) -> None:
        self._settings = settings
        self._detectors = detectors if detectors is not None else build_detectors(settings)
        self._lists = lists or TermLists.load(settings.allowlist_path, settings.denylist_path)
        self._cache: LruTtlCache[Analysis] = LruTtlCache(settings.cache_size, settings.cache_ttl_s)

    @property
    def detectors(self) -> list[Detector]:
        return list(self._detectors)

    def analyze(self, text: str) -> Analysis:
        if not text.strip():
            return Analysis([])
        key = hashlib.sha256(text.encode()).hexdigest()
        cached = self._cache.get(key)
        if cached is not None:
            return Analysis(cached.findings, cached.degraded, cache_hit=True)
        spans, degraded = self._detect(text)
        spans = [s for s in spans if not self._lists.is_allowed(text[s.start : s.end])]
        findings = merge(spans, text)
        for f in findings:
            f.decision = self.decide(f.score)
        result = Analysis(propagate([f for f in findings if f.decision is not Decision.IGNORE], text), degraded)
        if not degraded:
            self._cache.put(key, result)
        return result

    def _detect(self, text: str) -> tuple[list[Span], list[str]]:
        spans = self._lists.deny_spans(text)
        degraded: list[str] = []
        # Detectors that read a redacted view run last, after the others have found
        # what they can prove (see engine/redact.py).
        ordered = sorted(self._detectors, key=lambda d: getattr(d, "redacted_input", False))
        view: RedactedView | None = None
        for detector in ordered:
            try:
                if getattr(detector, "redacted_input", False):
                    view = view or redact(text, spans, self._settings.mask_threshold)
                    spans.extend(view.map_spans(detector.detect(view.text)))
                else:
                    spans.extend(detector.detect(text))
            except DetectorError as exc:
                if detector.name == "llm" and not self._settings.llm_required:
                    log.warning("detector skipped", extra={"detector": detector.name, "error": type(exc).__name__})
                    degraded.append(detector.name)
                    continue
                raise
        return spans, degraded

    def decide(self, score: float) -> Decision:
        """Map a score to a decision using the configured thresholds."""
        if score >= self._settings.mask_threshold:
            return Decision.MASK
        if score >= self._settings.review_threshold:
            return Decision.REVIEW
        return Decision.IGNORE


def build_detectors(settings: Settings) -> list[Detector]:
    """Regex always runs; NER and LLM are opt-in because they need models."""
    detectors: list[Detector] = [RegexDetector()]
    if settings.ner_enabled:
        from pii_guard.detectors.ner import NerDetector

        detectors.append(NerDetector(settings.ner_model, settings.review_threshold))
    if settings.llm_enabled:
        from pii_guard.detectors.llm import LlmDetector

        detectors.append(
            LlmDetector(
                settings.ollama_url,
                settings.ollama_model,
                settings.llm_timeout_s,
                parallel=settings.llm_parallel,
                reasons=settings.llm_reasons,
                keep_alive=settings.ollama_keep_alive,
                redact=settings.llm_redact,
                structured=settings.llm_structured,
                sensitive=settings.llm_sensitive,
            )
        )
    return detectors
