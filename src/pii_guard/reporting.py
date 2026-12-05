"""Write aggregate public reports; detailed reports stay in ignored local storage."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

from pii_guard.types import Label

ROOT = Path(__file__).resolve().parents[2]
PRIVATE_ROOTS = (ROOT / ".cache", ROOT / "private-reports")
METRICS = frozenset(
    [
        "cases",
        "successful_cases",
        "errors",
        "expected",
        "masked",
        "exact",
        "keep_total",
        "overmasked",
        "leaks",
        "roundtrip_failures",
        "full_masking_recall",
        "exact_boundary_recall",
        "total",
        "recall",
        "keep_rate",
        "samples",
        "min",
        "max",
        "mean",
        "median",
        "p50",
        "p95",
        "p99",
        "total_seconds",
        "minimum",
        "maximum",
        "first",
        "last",
        "logged_samples",
        "train_records",
        "selected_records",
        "optimizer_steps",
        "setup_seconds",
        "train_seconds",
        "warmup_load_seconds",
        "total_bytes",
        "bytes",
        "value",
        "available",
        "held_out_data_used",
        "trainable",
        "total_parameters",
        "trainable_parameters",
        "recovered",
        "regressed",
        "extra_masks",
        "restored",
        "pass_off",
        "pass_on",
    ]
)
CONTAINERS = frozenset(
    [
        "totals",
        "labels",
        "timings",
        "uncached_detection",
        "first_case",
        "warm_subsequent_cases",
        "cached_lookup",
        "stages",
        "base",
        "sensitive",
        "baseline_freeze",
        "peak_rss",
        "parameters",
        "loss_summary",
        "pass_off",
        "pass_on",
        "delta",
        "detection_seconds",
    ]
) | {label.value for label in Label}


def _metrics(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, Any] = {}
    for key, item in value.items():
        if key in CONTAINERS and isinstance(item, dict):
            result[key] = _metrics(item)
        elif key in METRICS and (
            item is None or type(item) in {int, bool} or (type(item) is float and math.isfinite(item))
        ):
            result[key] = item
    return result


def public_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Keep only fixed metric names and numeric values; never copy input labels or text."""
    return {
        "report_format": "public-summary-v1",
        "runtime_failed": bool(report.get("runtime_error")),
        **({"error_scope": "preflight"} if report.get("error_scope") == "preflight" else {}),
        **_metrics(report),
    }


def validate_report_path(path: Path, include_sensitive: bool) -> None:
    """Reject detailed output outside ignored project storage before running an experiment."""
    if include_sensitive and not any(path.resolve().is_relative_to(root.resolve()) for root in PRIVATE_ROOTS):
        raise ValueError("Detailed reports require --output/--report under .cache/ or private-reports/")
    if path.is_symlink():
        raise ValueError("Report output must not be a symbolic link")


def write_report(
    report: dict[str, Any], path: Path, *, include_sensitive: bool = False, exclusive: bool = False
) -> None:
    """Save an aggregate report, or explicitly requested private details with owner-only permissions."""
    validate_report_path(path, include_sensitive)
    payload = report if include_sensitive else public_summary(report)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | (os.O_EXCL if exclusive else os.O_TRUNC)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
