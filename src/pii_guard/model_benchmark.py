"""Offline model comparison using the production detector and masking policy.

Gold fragments are sparse: recall and keep-fragment checks are meaningful here,
whereas precision and F1 are deliberately not calculated.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from pii_guard.benchmark_schema import SCHEMA_NAMES, checkpoint_limits, schema_definition, schema_metadata
from pii_guard.config import Settings
from pii_guard.detectors.base import Detector
from pii_guard.detectors.dual_ner import DualSensitiveDetector, composition_metadata
from pii_guard.detectors.regex import RegexDetector
from pii_guard.engine.pipeline import Pipeline
from pii_guard.evaluation import Case, CaseFileError, evaluate, load_cases
from pii_guard.reporting import validate_report_path, write_report
from pii_guard.service import mask_all, resolve
from pii_guard.types import Decision

ROOT = Path(__file__).resolve().parents[2]
WARMUP_TEXT = "The fictional observatory studies distant stars and quiet planets."
MAX_CORPUS_BYTES = 32 * 1024 * 1024
MAX_CASES = 10_000
MAX_ADAPTER_CONTRACT_BYTES = 16 * 1024
OFFLINE_FLAGS = (
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "HF_HUB_DISABLE_TELEMETRY",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN",
)


def _adapter_contract(directory: Path) -> dict[str, object] | None:
    """Validate the optional local declaration of a purpose-specific adapter."""
    path = directory / "pii_guard_adapter.json"
    if path.is_symlink():
        raise ValueError("adapter contract must be a regular local file")
    if not path.exists():
        return None
    if not path.is_file():
        raise ValueError("adapter contract must be a regular local file")
    with path.open("rb") as stream:
        payload = stream.read(MAX_ADAPTER_CONTRACT_BYTES + 1)
    if len(payload) > MAX_ADAPTER_CONTRACT_BYTES:
        raise ValueError("adapter contract exceeds size bound")
    try:
        value = json.loads(payload)
    except (ValueError, UnicodeError) as exc:
        raise ValueError("invalid adapter contract JSON") from exc
    stage = composition_metadata(True)["stages"]["sensitive"]
    expected: dict[str, object] = {
        "format_version": 1,
        "training_policy": "sensitive-complete-v1",
        "required_composition": "dual-sensitive-v1",
        "target_schema_sha256": stage["schema_sha256"],
        "supervised_types": stage["schema"],
    }
    if not isinstance(value, dict) or type(value.get("format_version")) is not int or value != expected:
        raise ValueError("unsupported or inconsistent adapter contract")
    return {**expected, "metadata_sha256": hashlib.sha256(payload).hexdigest()}


def configure_offline() -> None:
    """Set local caches and offline flags before any neural library import."""
    for flag in OFFLINE_FLAGS:
        os.environ[flag] = "1"
    for name, directory in {
        "HF_HOME": "huggingface",
        "HF_HUB_CACHE": "huggingface/hub",
        "TRANSFORMERS_CACHE": "huggingface/transformers",
        "TORCH_HOME": "torch",
        "XDG_CACHE_HOME": "",
    }.items():
        os.environ[name] = str(ROOT / ".cache" / directory)


def validate_options(backend: str, model_dir: Path | None, threshold: float, without_regex: bool) -> Path | None:
    """Reject ambiguous backends and remote model identifiers before loading."""
    if backend not in {"regex", "gliner2"}:
        raise ValueError("backend must be regex or gliner2")
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("threshold must be finite and within (0, 1]")
    if backend == "regex":
        if model_dir is not None or without_regex:
            raise ValueError("regex backend accepts neither model-dir nor without-regex")
        return None
    if model_dir is None or not model_dir.is_dir():
        raise ValueError("gliner2 requires an existing local model directory")
    return model_dir.resolve()


def _load_corpus(path: Path) -> tuple[list[Case], list[dict[str, str]], str]:
    if path.stat().st_size > MAX_CORPUS_BYTES:
        raise CaseFileError(f"corpus exceeds {MAX_CORPUS_BYTES} bytes")
    content = path.read_bytes()
    cases = load_cases(path)
    if not cases or len(cases) > MAX_CASES:
        raise CaseFileError(f"corpus must contain 1..{MAX_CASES} cases")
    if len({case.id for case in cases}) != len(cases):
        raise CaseFileError("duplicate case IDs")
    metadata: list[dict[str, str]] = []
    for line in content.decode("utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        meta: dict[str, str] = {}
        for key in ("lang", "group"):
            value = raw.get(key, "unspecified")
            if not isinstance(value, str) or not value.strip():
                raise CaseFileError(f"{key} must be a nonempty string when present")
            meta[key] = value
        metadata.append(meta)
    for case in cases:
        if not case.id.strip() or any(not fragment for _, fragment in case.pii) or any(not x for x in case.keep):
            raise CaseFileError("case IDs and labelled/keep fragments must be nonempty")
    return cases, metadata, hashlib.sha256(content).hexdigest()


def _packages() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in ("pii-guard", "gliner2", "torch", "transformers", "huggingface-hub"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _model_fingerprints(
    directory: Path, names: tuple[str, ...] = ("config.json", "model.safetensors", "tokenizer.json")
) -> dict[str, str]:
    fingerprints: dict[str, str] = {}
    for name in names:
        path = directory / name
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        fingerprints[name] = digest.hexdigest()
    return fingerprints


def _peak_rss() -> dict[str, Any]:
    try:
        import resource
    except ImportError:
        return {"available": False, "scope": "process lifetime; resource module unavailable"}
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        value, unit = raw, "bytes"
    elif sys.platform.startswith("linux"):
        value, unit = raw * 1024, "bytes"
    else:
        value, unit = raw, "platform-dependent ru_maxrss units"
    return {"available": True, "value": value, "unit": unit, "scope": "process lifetime high-water mark"}


def _timings(values: list[float]) -> dict[str, float | int | None]:
    ordered = sorted(values)
    return {
        "samples": len(values),
        "total_seconds": sum(values),
        "median_seconds": statistics.median(values) if values else None,
        "p95_seconds": ordered[math.ceil(0.95 * len(values)) - 1] if values else None,
    }


def _inspect(detectors: list[Detector], case: Case, threshold: float) -> dict[str, Any]:
    # A fresh bounded cache per case prevents repeated texts from skipping inference.
    pipeline = Pipeline(Settings(review_threshold=threshold, cache_size=1), detectors=detectors)
    report = evaluate(pipeline, [case])
    started = time.perf_counter()
    analysis = pipeline.analyze(case.text)
    cached_seconds = time.perf_counter() - started
    findings = [f for f in resolve(analysis.findings, case.text, mask_all) if f.decision is Decision.MASK]
    boundaries = {(f.start, f.end) for f in findings}
    covered = {index for f in findings for index in range(f.start, f.end)}
    gold_coverage: list[dict[str, Any]] = []
    exact: Counter[str] = Counter()
    for label, fragment in case.pii:
        occurrences = list(re.finditer(f"(?={re.escape(fragment)})", case.text))
        if all((m.start(), m.start() + len(fragment)) in boundaries for m in occurrences):
            exact[label] += 1
        for match in occurrences:
            start, end = match.start(), match.start() + len(fragment)
            positions = [i for i in range(start, end) if not case.text[i].isspace()]
            count = sum(i in covered for i in positions)
            gold_coverage.append(
                {
                    "label": label,
                    "text": fragment,
                    "start": start,
                    "end": end,
                    "nonspace_covered": count,
                    "nonspace_total": len(positions),
                    "fully_masked": count == len(positions),
                    "exact_boundary": (start, end) in boundaries,
                }
            )
    traces = [
        d.last_trace
        for d in detectors
        if isinstance(d, DualSensitiveDetector)
        and d.last_trace.get("input_sha256") == hashlib.sha256(case.text.encode()).hexdigest()
    ]
    return {
        **({"composition_trace": traces[0]} if traces else {}),
        "id": case.id,
        "expected": len(case.pii),
        "masked": sum(report.found.values()),
        "exact": sum(exact.values()),
        "keep_total": report.keep_total,
        "labels": {
            label: {"total": total, "masked": report.found[label], "exact": exact[label]}
            for label, total in report.total.items()
        },
        "leaks": [{"label": label, "text": text} for _, label, text in report.leaks],
        "overmasked": [text for _, text in report.overmasked],
        "gold_coverage": gold_coverage,
        "findings": [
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
        "detection_seconds": report.seconds,
        "cached_lookup_seconds": cached_seconds,
    }


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [item for item in results if "error" not in item]
    total = sum(item["expected"] for item in successful)
    masked = sum(item["masked"] for item in successful)
    exact = sum(item["exact"] for item in successful)
    labels: dict[str, Counter[str]] = {}
    for item in successful:
        for label, counts in item["labels"].items():
            labels.setdefault(label, Counter()).update(counts)
    return {
        "cases": len(results),
        "successful_cases": len(successful),
        "errors": len(results) - len(successful),
        "expected": total,
        "masked": masked,
        "exact": exact,
        "full_masking_recall": masked / total if total else None,
        "exact_boundary_recall": exact / total if total else None,
        "keep_total": sum(item["keep_total"] for item in successful),
        "overmasked": sum(len(item["overmasked"]) for item in successful),
        "labels": {label: dict(counts) for label, counts in sorted(labels.items())},
    }


def run(
    backend: str,
    cases_path: Path,
    model_dir: Path | None = None,
    threshold: float = 0.35,
    without_regex: bool = False,
    schema: str = "production",
    *,
    adapter_dir: Path | None = None,
    composition: str = "single",
) -> dict[str, Any]:
    """Evaluate synthetic cases locally, keeping runtime failures out of quality metrics."""
    if composition not in {"single", "dual-sensitive-v1"}:
        raise ValueError("unknown composition")
    if composition == "dual-sensitive-v1" and (
        backend != "gliner2" or model_dir is None or adapter_dir is None or schema != "sensitive-v1"
    ):
        raise ValueError("dual-sensitive-v1 requires gliner2, local model-dir, adapter-dir and sensitive-v1 schema")
    if schema not in SCHEMA_NAMES or (backend == "regex" and schema != "production"):
        raise ValueError("experimental schemas require the gliner2 backend")
    local_model = validate_options(backend, model_dir, threshold, without_regex)
    local_adapter = None
    contract = None
    if adapter_dir is not None:
        from pii_guard.detectors.ner import validate_adapter_dir

        if local_model is None:
            raise ValueError("adapter-dir requires gliner2 and a local base model")
        local_adapter = validate_adapter_dir(adapter_dir)
        contract = _adapter_contract(local_adapter)
        if contract is not None and composition != contract["required_composition"]:
            raise ValueError("this adapter requires --composition dual-sensitive-v1 to protect original PII findings")
    cases, metadata, digest = _load_corpus(cases_path)
    detectors: list[Detector] = [] if without_regex else [RegexDetector()]
    report: dict[str, Any] = {
        "backend": backend,
        "composition": composition,
        "adapter_contract": contract,
        "adapter_dir": str(local_adapter) if local_adapter else None,
        "adapter_fingerprints_sha256": _model_fingerprints(
            local_adapter, ("adapter_config.json", "adapter_model.safetensors")
        )
        if local_adapter
        else None,
        "threshold": threshold,
        "regex_enabled": not without_regex,
        "corpus_sha256": digest,
        "packages": _packages(),
        "python": sys.version,
        "metric_scope": "Successful cases only; each gold fragment requires all occurrences. "
        "Exact boundaries ignore labels. Keep checks are sparse, not precision or F1.",
        "model_dir": str(local_model) if local_model else None,
        "timing_scope": "First scored case uses a fresh pipeline; neural detectors have already completed warmup. "
        "Cached lookup is retrieval only, not repeated inference; p95 uses nearest rank.",
        "warmup_load_seconds": None,
    }
    if local_model is not None:
        configure_offline()
        from pii_guard.detectors.ner import CHUNK_OVERLAP, CHUNK_SIZE, NerDetector

        if composition == "dual-sensitive-v1":
            report.update(composition_metadata(not without_regex))
        else:
            report.update(schema_metadata(schema))
        report["checkpoint_limits"] = checkpoint_limits(local_model)
        report["chunks"] = {"size_characters": CHUNK_SIZE, "overlap_characters": CHUNK_OVERLAP}
        report["offline_flags"] = {key: os.environ[key] for key in OFFLINE_FLAGS}
        report["model_file_bytes"] = sum(p.stat().st_size for p in local_model.rglob("*") if p.is_file())
        report["model_file_bytes_scope"] = (
            "Logical snapshot file bytes, following file symlinks; not allocated disk space"
        )
        report["model_fingerprints_sha256"] = _model_fingerprints(local_model)
        adapter_options: dict[str, Any] = {"adapter_dir": local_adapter} if local_adapter else {}
        neural: NerDetector
        if composition == "dual-sensitive-v1":
            if local_adapter is None:
                raise ValueError("dual-sensitive-v1 requires an adapter")
            neural = DualSensitiveDetector(
                str(local_model), threshold, adapter_dir=local_adapter, regex_enabled=not without_regex
            )
        elif schema == "production":
            neural = NerDetector(model_name=str(local_model), min_score=threshold, **adapter_options)
        else:
            labels, descriptions = schema_definition(schema)
            neural = NerDetector(
                model_name=str(local_model),
                min_score=threshold,
                label_map=labels,
                entity_descriptions=descriptions,
                **adapter_options,
            )
        started = time.perf_counter()
        try:
            neural.detect(WARMUP_TEXT)
        except Exception as exc:  # A failed warmup is a run failure, never a scored zero.
            report.update(runtime_error=type(exc).__name__, cases=[], peak_rss=_peak_rss())
            report["warmup_load_seconds"] = time.perf_counter() - started
            return report
        report["warmup_load_seconds"] = time.perf_counter() - started
        detectors.append(neural)
    results: list[dict[str, Any]] = []
    for case, meta in zip(cases, metadata, strict=True):
        try:
            item = _inspect(detectors, case, threshold)
        except Exception as exc:  # Continue to expose every failed case separately.
            item = {"id": case.id, "error": type(exc).__name__}
        results.append({**item, **meta})
    successful = [item for item in results if "error" not in item]
    times = [float(item["detection_seconds"]) for item in successful]
    report.update(
        totals=_summarize(results),
        cases=results,
        peak_rss=_peak_rss(),
        languages={
            key: _summarize([r for r in results if r["lang"] == key]) for key in sorted({r["lang"] for r in results})
        },
        groups={
            key: _summarize([r for r in results if r["group"] == key]) for key in sorted({r["group"] for r in results})
        },
        timings={
            "uncached_detection": _timings(times),
            "first_case": _timings([results[0]["detection_seconds"]] if "error" not in results[0] else []),
            "warm_subsequent_cases": _timings([r["detection_seconds"] for r in results[1:] if "error" not in r]),
            "cached_lookup": _timings([float(r["cached_lookup_seconds"]) for r in successful]),
        },
    )
    if composition == "dual-sensitive-v1":
        report["timings"]["stages"] = {
            stage: _timings(
                [float(r["composition_trace"]["stage_seconds"][stage]) for r in successful if "composition_trace" in r]
            )
            for stage in ("base", "baseline_freeze", "sensitive")
        }
    return report


def main(argv: list[str] | None = None) -> int:
    """Write the report; quality failures succeed, runtime failures exit nonzero."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("regex", "gliner2"), required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-sensitive", action="store_true", help="write private details under .cache/ only")
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--without-regex", action="store_true")
    parser.add_argument("--composition", choices=("single", "dual-sensitive-v1"), default="single")
    parser.add_argument("--schema", choices=SCHEMA_NAMES, default="production")
    args = parser.parse_args(argv)
    validate_report_path(args.output, args.include_sensitive)
    try:
        report = run(
            args.backend,
            args.cases,
            args.model_dir,
            args.threshold,
            args.without_regex,
            args.schema,
            adapter_dir=args.adapter_dir,
            composition=args.composition,
        )
    except (ValueError, OSError) as exc:
        report = {"runtime_error": type(exc).__name__, "error_scope": "preflight", "cases": []}
    write_report(report, args.output, include_sensitive=args.include_sensitive)
    print(json.dumps(report.get("totals", {"runtime_error": report.get("runtime_error")})))
    return int("runtime_error" in report or report["totals"]["errors"] > 0)
