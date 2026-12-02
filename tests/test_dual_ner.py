"""Shared-model composition tests without neural imports or real inference."""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pii_guard.benchmark_schema import SENSITIVE_DESCRIPTIONS
from pii_guard.config import Settings
from pii_guard.detectors.base import Detector
from pii_guard.detectors.dual_ner import DualSensitiveDetector, composition_metadata
from pii_guard.detectors.ner import LABEL_MAP
from pii_guard.detectors.regex import RegexDetector
from pii_guard.engine.pipeline import Pipeline
from pii_guard.types import Label, Span


class FakeModel:
    def __init__(self) -> None:
        self.enabled = True
        self.calls: list[tuple[bool, object, str]] = []
        self.fail: str | None = None

    @contextmanager
    def disable_adapter(self) -> Iterator[None]:
        assert self.enabled
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = True

    def eval(self) -> None:
        pass

    def extract_entities(self, text: str, schema: object, **kwargs: object) -> dict[str, Any]:
        enabled = self.enabled
        self.calls.append((enabled, schema, text))
        time.sleep(0.001)
        assert self.enabled == enabled
        assert kwargs == {"threshold": 0.35, "include_confidence": True, "include_spans": True}
        if self.fail == ("sensitive" if enabled else "base"):
            raise RuntimeError("fabricated inference failure")
        if enabled:
            return {
                "entities": {
                    "medical_condition": [{"text": "Mira has fake flu", "confidence": 0.8, "start": 0}],
                    "person": [{"text": "planets", "confidence": 1.0}],
                }
            }
        return {"entities": {"person": [{"text": "Mira", "confidence": 0.5, "start": 0}]}}


@pytest.fixture
def detector(tmp_path: Path) -> DualSensitiveDetector:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"fake")
    result = DualSensitiveDetector(str(tmp_path), 0.35, adapter_dir=adapter)
    result._model = FakeModel()
    return result


def test_actual_stage_schemas_states_and_unknown_adapted_labels(detector: DualSensitiveDetector) -> None:
    spans = detector.detect("Mira has fake flu; Mira visits planets")
    model = detector._model
    assert [entry[0] for entry in model.calls] == [False, True]
    assert model.calls[0][1] == list(LABEL_MAP)
    assert model.calls[1][1] == {key: {"description": value} for key, value in SENSITIVE_DESCRIPTIONS.items()}
    assert model.enabled
    assert not any(span.start >= 30 for span in spans)
    assert any(span.label is Label.OTHER for span in spans)
    assert len(detector.last_trace["baseline_protected_findings"]) == 2


@pytest.mark.parametrize("stage", ["base", "sensitive"])
def test_failure_restores_adapter_releases_lock_and_clears_trace(detector: DualSensitiveDetector, stage: str) -> None:
    detector.detect("Mira has fake flu")
    detector._model.fail = stage
    with pytest.raises(RuntimeError, match="fabricated"):
        detector.detect("Mira has fake flu")
    assert detector._model.enabled
    assert detector.last_trace == {}
    assert detector._lock.acquire(blocking=False)
    detector._lock.release()
    detector._model.fail = None
    assert detector.detect("Mira has fake flu")


def test_threads_cannot_interleave_toggle_sequences(detector: DualSensitiveDetector) -> None:
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(detector.detect, [f"Mira has fake flu; case {i}" for i in range(12)]))
    calls = detector._model.calls
    assert [call[0] for call in calls] == [False, True] * 12
    assert all(calls[i][2] == calls[i + 1][2] for i in range(0, len(calls), 2))
    assert detector._model.enabled


def test_baseline_repeated_names_and_regex_coverage_survive_overlay(detector: DualSensitiveDetector) -> None:
    text = "Mira has fake flu; Mira emails mira@example.test; mira@example.test visits planets"

    class BaseSpans:
        name = "ner"

        def detect(self, text: str) -> list[Span]:
            return [Span(0, 4, Label.PERSON, 0.5, self.name)]

    baseline = Pipeline(Settings(cache_size=0), detectors=[RegexDetector(), BaseSpans()]).analyze(text)
    combined = Pipeline(Settings(cache_size=0), detectors=[RegexDetector(), detector]).analyze(text)
    baseline_positions = {i for f in baseline.findings for i in range(f.start, f.end)}
    combined_positions = {i for f in combined.findings for i in range(f.start, f.end)}
    assert baseline_positions <= combined_positions
    second = text.index("Mira", 4)
    assert set(range(second, second + 4)) <= combined_positions
    assert any(f.start == second for f in combined.findings)


def test_regex_ablation_and_last_trace_bound(detector: DualSensitiveDetector) -> None:
    detector._regex_enabled = False
    detector.detect("Mira emails mira@example.test")
    assert all(f["label"] == "PERSON" for f in detector.last_trace["baseline_protected_findings"])
    detector.detect("quiet planets")
    assert detector.last_trace["baseline_protected_findings"] == []


@pytest.mark.parametrize("regex_enabled", [False, True])
def test_declared_credential_overlay_respects_regex_ablation(
    detector: DualSensitiveDetector, regex_enabled: bool
) -> None:
    detector._regex_enabled = regex_enabled
    text = "Moje hasło to syntheticCobalt74."
    spans = detector.detect(text)
    covered = {i for span in spans for i in range(span.start, span.end)}
    start = text.index("syntheticCobalt74")
    assert set(range(start, start + len("syntheticCobalt74"))).issubset(covered) is regex_enabled
    assert bool(detector.last_trace["declared_credential_findings"]) is regex_enabled
    assert composition_metadata(regex_enabled)["declared_credentials_enabled"] is regex_enabled
    assert len(detector._model.calls) == 2


def test_quoted_credential_repeat_is_frozen_before_wider_neural_overlay(detector: DualSensitiveDetector) -> None:
    text = 'My password is "amber maple seven". Repeat amber maple seven.'
    wider = 'My password is "amber maple seven"'

    class WiderModel(FakeModel):
        def extract_entities(self, text: str, schema: object, **kwargs: object) -> dict[str, Any]:
            super().extract_entities(text, schema, **kwargs)
            if not self.enabled:
                return {"entities": {}}
            return {"entities": {"personal_financial_situation": [{"text": wider, "start": 0, "confidence": 0.99}]}}

    detector._model = WiderModel()
    findings = Pipeline(Settings(cache_size=0), detectors=[detector]).analyze(text).findings
    covered = {i for f in findings for i in range(f.start, f.end)}
    first = text.index("amber maple seven")
    second = text.index("amber maple seven", first + 1)
    assert set(range(second, second + len("amber maple seven"))) <= covered
    assert detector.last_trace["baseline_protected_findings"] == []
    assert detector.last_trace["declared_credential_findings"] == 2


def test_only_one_base_load_and_adapter_attachment(
    detector: DualSensitiveDetector, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = FakeModel()
    loads: list[tuple[object, ...]] = []
    attachments: list[tuple[object, ...]] = []

    def load(*args: object, **kwargs: object) -> FakeModel:
        loads.append(args)
        assert kwargs == {"local_files_only": True, "token": False}
        return model

    def attach(*args: object, **kwargs: object) -> FakeModel:
        attachments.append(args)
        assert args[0] is model
        assert kwargs == {"is_trainable": False, "local_files_only": True, "token": False}
        return model

    monkeypatch.setitem(sys.modules, "gliner2", SimpleNamespace(GLiNER2=SimpleNamespace(from_pretrained=load)))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=SimpleNamespace(from_pretrained=attach)))
    detector._model = None
    detector.detect("Mira has fake flu")
    detector.detect("Mira has fake flu")
    assert len(loads) == len(attachments) == 1
    assert detector._sensitive._model is None


def test_stage_metadata_fingerprints_actual_conditioning() -> None:
    metadata = composition_metadata(True)
    assert metadata["baseline_frozen_before_overlay"]
    assert metadata["name_completion"] == (
        "split first/middle/last or first with adjacent surname; after original base merge/decision/propagation freeze"
    )
    assert metadata["base_model_allocations"] == metadata["adapter_attachments"] == 1
    base, sensitive = metadata["stages"]["base"], metadata["stages"]["sensitive"]
    assert base["schema"] == list(LABEL_MAP)
    assert base["schema_descriptions"] == {}
    assert len(base["schema"]) == 22
    assert sensitive["schema_descriptions"] == SENSITIVE_DESCRIPTIONS
    assert len(sensitive["schema"]) == 4
    assert base["schema_sha256"] != sensitive["schema_sha256"]
    assert metadata == composition_metadata(True)


@pytest.mark.parametrize("regex_enabled", [False, True])
def test_name_completion_preserves_propagated_first_and_last_names_after_fake_peft_load(
    detector: DualSensitiveDetector, monkeypatch: pytest.MonkeyPatch, regex_enabled: bool
) -> None:
    text = "Mirabel Fable Cloudmere; call Mirabel or Cloudmere via mira@example.test."
    first, last = "Mirabel", "Cloudmere"
    raw = [
        Span(0, len(first), Label.PERSON, 0.93, "ner", "first_name"),
        Span(text.index(last), text.index(last) + len(last), Label.PERSON, 0.91, "ner", "last_name"),
    ]

    class SplitNameModel(FakeModel):
        def extract_entities(self, text: str, schema: object, **kwargs: object) -> dict[str, Any]:
            if self.enabled:
                return {"entities": {}}
            return {
                "entities": {
                    span.reason: [{"text": text[span.start : span.end], "start": span.start, "confidence": span.score}]
                    for span in raw
                }
            }

    model = SplitNameModel()
    loads: list[str] = []

    def load(*args: object, **kwargs: object) -> SplitNameModel:
        loads.append("base")
        return model

    def attach(*args: object, **kwargs: object) -> SplitNameModel:
        loads.append("adapter")
        return model

    monkeypatch.setitem(sys.modules, "gliner2", SimpleNamespace(GLiNER2=SimpleNamespace(from_pretrained=load)))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=SimpleNamespace(from_pretrained=attach)))
    detector._model = None
    detector._regex_enabled = regex_enabled

    class BaseSpans:
        name = "ner"

        def detect(self, text: str) -> list[Span]:
            return raw

    base_detectors: list[Detector] = [BaseSpans()]
    baseline = Pipeline(
        Settings(cache_size=0), detectors=[RegexDetector(), *base_detectors] if regex_enabled else base_detectors
    ).analyze(text)
    combined = Pipeline(Settings(cache_size=0), detectors=[detector]).analyze(text)
    baseline_positions = {i for finding in baseline.findings for i in range(finding.start, finding.end)}
    combined_positions = {i for finding in combined.findings for i in range(finding.start, finding.end)}
    assert baseline_positions <= combined_positions
    for name in (first, last):
        repeated = text.index(name, text.index(name) + len(name))
        assert set(range(repeated, repeated + len(name))) <= combined_positions
        assert any(finding["start"] == repeated for finding in detector.last_trace["baseline_protected_findings"])
    assert set(range(text.index("Fable"), text.index("Fable") + len("Fable"))) <= combined_positions
    assert loads == ["base", "adapter"]
    assert model.enabled


def test_skipped_empty_input_does_not_report_previous_case_trace(detector: DualSensitiveDetector) -> None:
    from pii_guard.evaluation import Case
    from pii_guard.model_benchmark import _inspect

    detector.detect("Mira has fake flu")
    result = _inspect([detector], Case("blank", "   ", (), ()), 0.35)
    assert "composition_trace" not in result
    assert result["findings"] == []


@pytest.mark.parametrize("regex_enabled", [False, True])
def test_adjacent_surname_preserves_frozen_repeated_standalone_first_name(
    detector: DualSensitiveDetector, regex_enabled: bool
) -> None:
    text = "Miłosz Chmurowy czeka; contact Miłosz via mira@example.test."
    raw = [Span(0, 6, Label.PERSON, 0.584, "ner", "first_name")]

    class FirstNameModel(FakeModel):
        def extract_entities(self, text: str, schema: object, **kwargs: object) -> dict[str, Any]:
            if self.enabled:
                return {"entities": {}}
            return {"entities": {"first_name": [{"text": "Miłosz", "start": 0, "confidence": 0.584}]}}

    class BaseSpans:
        name = "ner"

        def detect(self, text: str) -> list[Span]:
            return raw

    detector._model = FirstNameModel()
    detector._regex_enabled = regex_enabled
    base_detectors: list[Detector] = [BaseSpans()]
    if regex_enabled:
        base_detectors.insert(0, RegexDetector())
    baseline = Pipeline(Settings(cache_size=0), detectors=base_detectors).analyze(text)
    combined = Pipeline(Settings(cache_size=0), detectors=[detector]).analyze(text)
    baseline_positions = {i for finding in baseline.findings for i in range(finding.start, finding.end)}
    combined_positions = {i for finding in combined.findings for i in range(finding.start, finding.end)}
    assert baseline_positions <= combined_positions
    assert set(range(len("Miłosz Chmurowy"))) <= combined_positions
    repeated = text.index("Miłosz", 1)
    assert set(range(repeated, repeated + len("Miłosz"))) <= combined_positions
    assert any(finding["start"] == repeated for finding in detector.last_trace["baseline_protected_findings"])
