"""Offline runner tests use fabricated spans and never import model libraries."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from pii_guard import model_benchmark as benchmark
from pii_guard.detectors.base import DetectorError
from pii_guard.detectors.dual_ner import composition_metadata
from pii_guard.evaluation import Case, CaseFileError
from pii_guard.model_benchmark import main
from pii_guard.types import Label, Span


class FakeDetector:
    name = "fake"

    def __init__(self) -> None:
        self.calls = 0

    def detect(self, text: str) -> list[Span]:
        self.calls += 1
        return [Span(0, 4, Label.PERSON, 1, self.name)]


def corpus(tmp_path: Path, rows: list[dict[str, object]]) -> Path:
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


def test_partial_inflection_and_repeated_occurrences() -> None:
    fake = FakeDetector()
    partial = benchmark._inspect([fake], Case("partial", "Miraа", (("PERSON", "Miraа"),), ()), 0.35)
    assert partial["masked"] == partial["exact"] == 0
    repeated = benchmark._inspect([fake], Case("repeat", "Mira Mira", (("PERSON", "Mira"),), ()), 0.35)
    assert repeated["masked"] == repeated["exact"] == 1  # Production propagation covers the repeated name.
    assert [(item["start"], item["end"]) for item in repeated["gold_coverage"]] == [(0, 4), (5, 9)]
    assert all(item["fully_masked"] and item["exact_boundary"] for item in repeated["gold_coverage"])
    assert fake.calls == 2  # Cached findings retrieval performs no additional detection.


def test_exact_boundaries_ignore_label_and_reject_wider_spans() -> None:
    result = benchmark._inspect([FakeDetector()], Case("wrong-label", "Mira", (("ADDRESS", "Mira"),), ()), 0.35)
    assert result["exact"] == 1
    assert result["gold_coverage"][0]["exact_boundary"] is True
    wider = benchmark._inspect([FakeDetector()], Case("wide", "Mira", (("PERSON", "Mir"),), ()), 0.35)
    assert wider["masked"] == 1
    assert wider["exact"] == 0
    assert wider["gold_coverage"][0]["fully_masked"] is True
    assert wider["gold_coverage"][0]["exact_boundary"] is False


def test_language_group_aggregation_and_quality_exit(tmp_path: Path) -> None:
    path = corpus(
        tmp_path,
        [
            {"id": "a", "text": "Mira", "pii": [{"label": "PERSON", "text": "Mira"}], "lang": "pl", "group": "names"},
            {"id": "b", "text": "quiet planets", "keep": ["planets"]},
        ],
    )
    report = benchmark.run("regex", path)
    assert report["totals"]["masked"] == 0
    assert report["languages"]["pl"]["expected"] == 1
    assert report["languages"]["unspecified"]["keep_total"] == 1
    assert report["groups"]["names"]["cases"] == 1
    assert len(report["corpus_sha256"]) == 64
    assert report["timings"]["uncached_detection"]["samples"] == 2
    assert main(["--backend", "regex", "--cases", str(path), "--output", str(tmp_path / "report.json")]) == 0


def test_case_failures_are_not_scored_as_zeros(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class BrokenDetector:
        name = "broken"

        def detect(self, text: str) -> list[Span]:
            raise DetectorError("fabricated failure")

    monkeypatch.setattr(benchmark, "RegexDetector", BrokenDetector)
    path = corpus(tmp_path, [{"id": "failure", "text": "Mira", "pii": [{"label": "PERSON", "text": "Mira"}]}])
    report = benchmark.run("regex", path)
    assert report["totals"]["errors"] == 1
    assert report["totals"]["expected"] == 0
    assert report["totals"]["full_masking_recall"] is None
    assert "masked" not in report["cases"][0]
    assert main(["--backend", "regex", "--cases", str(path), "--output", str(tmp_path / "error.json")]) == 1


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"id": "a", "text": "x"}, {"id": "a", "text": "x"}],
        [{"id": "a", "text": "x", "lang": None}],
        [{"id": "a", "text": "x", "group": []}],
    ],
)
def test_invalid_corpus(tmp_path: Path, rows: list[dict[str, object]]) -> None:
    with pytest.raises(CaseFileError):
        benchmark.run("regex", corpus(tmp_path, rows))


@pytest.mark.parametrize("threshold", [0, -1, 1.1, float("nan"), float("inf")])
def test_invalid_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="threshold"):
        benchmark.validate_options("regex", None, threshold, False)


def test_invalid_backend_options(tmp_path: Path) -> None:
    for backend, model, ablation in [
        ("regex", tmp_path, False),
        ("regex", None, True),
        ("gliner2", None, False),
        ("gliner2", tmp_path / "missing", False),
    ]:
        with pytest.raises(ValueError):
            benchmark.validate_options(backend, model, 0.35, ablation)


def test_neural_offline_setup_and_warmup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pii_guard.detectors import ner

    calls: list[str] = []

    class FakeNer:
        name = "ner"

        def __init__(self, model_name: str, min_score: float) -> None:
            assert Path(model_name) == tmp_path.resolve()
            assert min_score == 0.45
            assert all(os.environ[key] == "1" for key in benchmark.OFFLINE_FLAGS)
            assert Path(os.environ["HF_HOME"]).is_relative_to(benchmark.ROOT / ".cache")

        def detect(self, text: str) -> list[Span]:
            calls.append(text)
            return []

    monkeypatch.setattr(ner, "NerDetector", FakeNer)
    for key in (
        *benchmark.OFFLINE_FLAGS,
        "HF_HOME",
        "HF_HUB_CACHE",
        "TRANSFORMERS_CACHE",
        "TORCH_HOME",
        "XDG_CACHE_HOME",
    ):
        monkeypatch.setenv(key, "original")
    path = corpus(tmp_path, [{"id": "a", "text": "fabricated note"}])
    report = benchmark.run("gliner2", path, tmp_path, 0.45, True)
    assert calls == [benchmark.WARMUP_TEXT, "fabricated note"]
    assert report["warmup_load_seconds"] >= 0
    assert report["chunks"]["size_characters"] == ner.CHUNK_SIZE
    assert report["label_map"]["full_name"] == "PERSON"
    assert report["totals"]["errors"] == 0


def test_warmup_error_is_run_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pii_guard.detectors import ner

    class BrokenNer:
        name = "ner"

        def __init__(self, model_name: str, min_score: float) -> None:
            pass

        def detect(self, text: str) -> list[Span]:
            raise DetectorError("warmup failed")

    monkeypatch.setattr(ner, "NerDetector", BrokenNer)
    monkeypatch.setattr(benchmark, "configure_offline", lambda: None)
    for key in benchmark.OFFLINE_FLAGS:
        monkeypatch.setenv(key, "1")
    path = corpus(tmp_path, [{"id": "a", "text": "fabricated note"}])
    report = benchmark.run("gliner2", path, tmp_path)
    assert report["runtime_error"] == "DetectorError"
    assert "warmup failed" not in json.dumps(report)
    assert report["cases"] == []
    assert "totals" not in report


def test_preflight_error_written_as_failed_report(tmp_path: Path) -> None:
    output = tmp_path / "preflight.json"
    assert main(["--backend", "gliner2", "--cases", str(tmp_path / "missing.jsonl"), "--output", str(output)]) == 1
    report = json.loads(output.read_text())
    assert report["report_format"] == "public-summary-v1"
    assert report["runtime_failed"] is True
    assert "totals" not in report


def test_shipped_corpus_is_balanced_and_unambiguous() -> None:
    path = benchmark.ROOT / "examples/eval/local-models-v1.jsonl"
    cases, metadata, _ = benchmark._load_corpus(path)
    assert len(cases) == 48
    assert {language: sum(meta["lang"] == language for meta in metadata) for language in ("ru", "en", "pl")} == {
        "ru": 16,
        "en": 16,
        "pl": 16,
    }
    assert len({case.id for case in cases}) == len(cases)
    for case in cases:
        for _, fragment in case.pii:
            assert all(fragment not in keep and keep not in fragment for keep in case.keep)


def test_repeated_fragment_requires_every_occurrence() -> None:
    result = benchmark._inspect([FakeDetector()], Case("repeat-ending", "Mira Miraа", (("PERSON", "Mira"),), ()), 0.35)
    assert result["masked"] == result["exact"] == 0


def test_model_fingerprint_streams_existing_known_files(tmp_path: Path) -> None:
    import hashlib

    payload = b"fabricated weights" * 100_000
    (tmp_path / "model.safetensors").write_bytes(payload)
    (tmp_path / "config.json").write_text("{}")
    assert benchmark._model_fingerprints(tmp_path) == {
        "model.safetensors": hashlib.sha256(payload).hexdigest(),
        "config.json": hashlib.sha256(b"{}").hexdigest(),
    }


def test_schema_hash_is_deterministic_and_covers_definition() -> None:
    import hashlib

    from pii_guard.benchmark_schema import schema_metadata

    first = schema_metadata("sensitive-v1")
    assert first == schema_metadata("sensitive-v1")
    assert first["schema_sha256"] != schema_metadata("production")["schema_sha256"]
    definition = {key: value for key, value in first.items() if key != "schema_sha256"}
    encoded = json.dumps(definition, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    assert first["schema_sha256"] == hashlib.sha256(encoded).hexdigest()
    assert first["label_map"]["medical_condition"] == "OTHER"


def test_experimental_schema_rejected_for_regex_and_unknown_schema(tmp_path: Path) -> None:
    for schema in ("sensitive-v1", "unknown"):
        with pytest.raises(ValueError, match="schema"):
            benchmark.run("regex", tmp_path / "missing", schema=schema)


def test_sensitive_benchmark_passes_kwargs_and_reports_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pii_guard.detectors import ner

    received: dict[str, object] = {}

    class SchemaNer:
        name = "ner"

        def __init__(self, model_name: str, min_score: float, **kwargs: object) -> None:
            received.update(kwargs)

        def detect(self, text: str) -> list[Span]:
            return []

    monkeypatch.setattr(ner, "NerDetector", SchemaNer)
    monkeypatch.setattr(benchmark, "configure_offline", lambda: None)
    for key in benchmark.OFFLINE_FLAGS:
        monkeypatch.setenv(key, "1")
    (tmp_path / "config.json").write_text('{"max_width": 8}')
    path = corpus(tmp_path, [{"id": "a", "text": "fabricated note"}])
    report = benchmark.run("gliner2", path, tmp_path, schema="sensitive-v1")
    assert report["schema_name"] == "sensitive-v1"
    assert report["schema_descriptions"] == received["entity_descriptions"]
    assert len(report["schema"]) == 26
    assert report["checkpoint_limits"] == {"max_width": 8}


@pytest.mark.parametrize("config", ["[]", '{"max_width": true}', '{"max_width": -1}', '{"max_width": "8"}'])
def test_checkpoint_limits_validate_json(tmp_path: Path, config: str) -> None:
    from pii_guard.benchmark_schema import checkpoint_limits

    (tmp_path / "config.json").write_text(config)
    with pytest.raises(ValueError):
        checkpoint_limits(tmp_path)


def test_coverage_exposes_partial_sensitive_clause_and_repeated_occurrences() -> None:
    class PartialDetector:
        name = "partial"

        def detect(self, text: str) -> list[Span]:
            return [Span(5, 18, Label.OTHER, 0.8, self.name, "medical_condition")]

    text = "Mira has fake flu; Mira has fake flu."
    result = benchmark._inspect([PartialDetector()], Case("partial", text, (("OTHER", "Mira has fake flu"),), ()), 0.35)
    assert result["masked"] == result["exact"] == 0
    coverage = result["gold_coverage"]
    assert [(item["start"], item["end"]) for item in coverage] == [(0, 17), (19, 36)]
    assert all(item["nonspace_covered"] < item["nonspace_total"] for item in coverage)
    assert all(not item["fully_masked"] and not item["exact_boundary"] for item in coverage)
    assert result["findings"] == [
        {
            "start": 5,
            "end": 18,
            "label": "OTHER",
            "score": 0.8,
            "sources": ["partial"],
            "reason": "medical_condition",
            "text": "has fake flu;",
        }
    ]


def test_adapter_rejected_for_regex_and_missing_weights(tmp_path: Path) -> None:
    path = corpus(tmp_path, [{"id": "fake", "text": "quiet planets"}])
    with pytest.raises(ValueError, match="requires gliner2"):
        benchmark.run("regex", path, adapter_dir=tmp_path)
    with pytest.raises(ValueError, match="native local PEFT"):
        benchmark.run("gliner2", path, model_dir=tmp_path, adapter_dir=tmp_path)


def adapter_contract() -> dict[str, object]:
    stage = composition_metadata(True)["stages"]["sensitive"]
    return {
        "format_version": 1,
        "training_policy": "sensitive-complete-v1",
        "required_composition": "dual-sensitive-v1",
        "target_schema_sha256": stage["schema_sha256"],
        "supervised_types": stage["schema"],
    }


def test_sensitive_only_adapter_cannot_run_as_single_pass(tmp_path: Path) -> None:
    (tmp_path / "adapter_config.json").write_text("{}")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"fake")
    (tmp_path / "pii_guard_adapter.json").write_text(json.dumps(adapter_contract()))
    # Rejection must precede even corpus loading, let alone expensive model loading.
    with pytest.raises(ValueError, match="requires --composition dual-sensitive-v1"):
        benchmark.run("gliner2", tmp_path / "absent.jsonl", model_dir=tmp_path, adapter_dir=tmp_path)


@pytest.mark.parametrize("problem", ["json", "size", "version", "hash", "types", "symlink"])
def test_invalid_adapter_contract_is_rejected(tmp_path: Path, problem: str) -> None:
    value = adapter_contract()
    if problem == "version":
        value["format_version"] = True
    elif problem == "hash":
        value["target_schema_sha256"] = "wrong"
    elif problem == "types":
        value["supervised_types"] = ["person"]
    path = tmp_path / "pii_guard_adapter.json"
    if problem == "symlink":
        (tmp_path / "metadata.json").write_text(json.dumps(value))
        path.symlink_to(tmp_path / "metadata.json")
    else:
        path.write_text("{" if problem == "json" else "x" * 20_000 if problem == "size" else json.dumps(value))
    with pytest.raises(ValueError):
        benchmark._adapter_contract(tmp_path)


def test_adapter_contract_is_fingerprinted_and_legacy_is_optional(tmp_path: Path) -> None:
    import hashlib

    assert benchmark._adapter_contract(tmp_path) is None
    payload = json.dumps(adapter_contract()).encode()
    (tmp_path / "pii_guard_adapter.json").write_bytes(payload)
    contract = benchmark._adapter_contract(tmp_path)
    assert contract == {**adapter_contract(), "metadata_sha256": hashlib.sha256(payload).hexdigest()}


def test_adapter_metadata_and_forwarding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    from pii_guard.detectors import ner

    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"synthetic adapter")
    observed: list[dict[str, object]] = []

    class AdapterDetector:
        name = "fake"

        def __init__(self, **kwargs: object) -> None:
            observed.append(kwargs)

        def detect(self, text: str) -> list[Span]:
            return []

    monkeypatch.setattr(ner, "NerDetector", AdapterDetector)
    path = corpus(tmp_path, [{"id": "fake", "text": "quiet planets"}])
    report = benchmark.run("gliner2", path, model_dir=tmp_path, adapter_dir=adapter)
    assert observed[0]["adapter_dir"] == adapter.resolve()
    assert report["adapter_dir"] == str(adapter.resolve())
    assert (
        report["adapter_fingerprints_sha256"]["adapter_model.safetensors"]
        == hashlib.sha256(b"synthetic adapter").hexdigest()
    )
    assert report["totals"]["errors"] == 0


def test_composition_defaults_and_cli_option(tmp_path: Path) -> None:
    path = corpus(tmp_path, [{"id": "fake", "text": "quiet planets"}])
    assert benchmark.run("regex", path)["composition"] == "single"
    output = tmp_path / "dual-preflight.json"
    assert (
        main(
            [
                "--backend",
                "regex",
                "--cases",
                str(path),
                "--output",
                str(output),
                "--composition",
                "dual-sensitive-v1",
            ]
        )
        == 1
    )
    assert json.loads(output.read_text())["error_scope"] == "preflight"


@pytest.mark.parametrize(
    ("backend", "model", "adapter", "schema", "composition"),
    [
        ("regex", True, True, "sensitive-v1", "dual-sensitive-v1"),
        ("gliner2", False, True, "sensitive-v1", "dual-sensitive-v1"),
        ("gliner2", True, False, "sensitive-v1", "dual-sensitive-v1"),
        ("gliner2", True, True, "production", "dual-sensitive-v1"),
        ("gliner2", True, True, "sensitive-v1", "unknown"),
    ],
)
def test_composition_preflight_before_corpus_load(
    tmp_path: Path, backend: str, model: bool, adapter: bool, schema: str, composition: str
) -> None:
    with pytest.raises(ValueError):
        benchmark.run(
            backend,
            tmp_path / "absent-corpus",
            model_dir=tmp_path if model else None,
            adapter_dir=tmp_path if adapter else None,
            schema=schema,
            composition=composition,
        )


@pytest.mark.parametrize("without_regex", [False, True])
def test_dual_report_stage_traces_and_regex_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, without_regex: bool
) -> None:
    from collections.abc import Iterator
    from contextlib import contextmanager
    from typing import Any

    from pii_guard.detectors.dual_ner import DualSensitiveDetector

    class FakeModel:
        enabled = True

        @contextmanager
        def disable_adapter(self) -> Iterator[None]:
            self.enabled = False
            try:
                yield
            finally:
                self.enabled = True

        def extract_entities(self, text: str, schema: object, **kwargs: object) -> dict[str, Any]:
            if self.enabled:
                return {"entities": {}}
            return {"entities": {"person": [{"text": "Mira", "confidence": 0.6, "start": 0}]}}

    model = FakeModel()
    monkeypatch.setattr(DualSensitiveDetector, "_load", lambda self: model)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"fake")
    (adapter / "pii_guard_adapter.json").write_text(json.dumps(adapter_contract()))
    path = corpus(
        tmp_path,
        [
            {"id": "a", "text": "Mira emails mira@example.test"},
            {"id": "b", "text": "quiet planets"},
        ],
    )
    report = benchmark.run(
        "gliner2",
        path,
        tmp_path,
        without_regex=without_regex,
        schema="sensitive-v1",
        adapter_dir=adapter,
        composition="dual-sensitive-v1",
    )
    assert report["composition"] == "dual-sensitive-v1"
    assert report["adapter_contract"]["training_policy"] == "sensitive-complete-v1"
    assert report["regex_enabled"] == report["baseline_regex_enabled"] == (not without_regex)
    assert len(report["stages"]["base"]["schema"]) == 22
    assert len(report["stages"]["sensitive"]["schema"]) == 4
    first, second = [case["composition_trace"] for case in report["cases"]]
    assert {f["label"] for f in first["baseline_protected_findings"]} == (
        {"PERSON"} if without_regex else {"PERSON", "EMAIL"}
    )
    assert second["baseline_protected_findings"] == []
    assert all(stage["samples"] == 2 for stage in report["timings"]["stages"].values())
    assert report["totals"]["errors"] == 0
