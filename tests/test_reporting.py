"""Public reports cannot echo arbitrary input strings or local environment metadata."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from pii_guard import reporting
from pii_guard.model_benchmark import main


def test_summary_retains_metrics_without_input_text_or_input_defined_keys() -> None:
    secret = "Fictional#Suffix"
    report = {
        "totals": {"masked": 2, "expected": 3, "labels": {"PERSON": {"total": 3}, secret: {"total": 99}}},
        "timings": {"uncached_detection": {"mean": 0.1, "max": 0.4}},
        "cases": [{"id": secret, "findings": [{"text": secret}], "output": secret}],
        "groups": {secret: {"cases": 1}},
        "languages": {secret: {"expected": 2}},
        "model_dir": "/home/synthetic/model",
        "runtime_error": secret,
        "train_seconds": 4.0,
    }
    summary = reporting.public_summary(report)
    assert secret not in json.dumps(summary)
    assert "/home/" not in json.dumps(summary)
    assert summary["totals"] == {"masked": 2, "expected": 3, "labels": {"PERSON": {"total": 3}}}
    assert summary["timings"]["uncached_detection"]["mean"] == 0.1
    assert summary["runtime_failed"] is True


def test_cli_default_report_does_not_repeat_even_case_ids(tmp_path: Path) -> None:
    corpus = tmp_path / "cases.jsonl"
    value = "synthetic.contact@example.org"
    corpus.write_text(json.dumps({"id": value, "text": value, "pii": [{"label": "EMAIL", "text": value}]}))
    output = tmp_path / "public.json"
    assert main(["--backend", "regex", "--cases", str(corpus), "--output", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["totals"]["masked"] == 1
    assert value not in output.read_text()
    assert "cases" not in report


def test_detailed_reports_are_confined_and_owner_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    private = tmp_path / ".cache"
    monkeypatch.setattr(reporting, "PRIVATE_ROOTS", (private,))
    report = {"cases": [{"text": "synthetic only"}]}
    with pytest.raises(ValueError, match="Detailed reports"):
        reporting.write_report(report, tmp_path / "public.json", include_sensitive=True)
    output = private / "report.json"
    reporting.write_report(report, output, include_sensitive=True)
    assert json.loads(output.read_text()) == report
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    output.chmod(0o644)
    reporting.write_report(report, output, include_sensitive=True)
    assert stat.S_IMODE(output.stat().st_mode) == 0o600


def test_report_rejects_symlink_escape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    private = tmp_path / ".cache"
    private.mkdir()
    monkeypatch.setattr(reporting, "PRIVATE_ROOTS", (private,))
    (private / "escape").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="Detailed reports"):
        reporting.write_report({}, private / "escape/report.json", include_sensitive=True)
    target = tmp_path / "target.json"
    target.write_text("unchanged")
    link = private / "link.json"
    link.symlink_to(target)
    with pytest.raises(ValueError):
        reporting.write_report({}, link)
    assert target.read_text() == "unchanged"
