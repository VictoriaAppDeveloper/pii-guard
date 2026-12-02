"""Check experiment compatibility and value-level audit differences offline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pii_guard.audit_compare import compare_audits


def report(sensitive: bool, leaks: list[tuple[str, str]], overmasked: list[str] | None = None) -> dict[str, object]:
    extra = overmasked or []
    counts = {"expected": 3, "masked": 3 - len(leaks), "keep_total": 2}
    return {
        "mode": "regex+llm",
        "corpus_sha256": "synthetic-corpus-hash",
        "model": {"name": "test-local", "digest": "synthetic-model-digest"},
        "settings": {"llm_enabled": True, "llm_sensitive": sensitive},
        "totals": {
            **counts,
            "cases": 1,
            "leaks": len(leaks),
            "overmasked": len(extra),
            "errors": 0,
            "roundtrip_failures": 0,
        },
        "cases": [
            {
                "id": "sample",
                "group": "synthetic",
                **counts,
                "roundtrip_ok": True,
                "seconds": 1.0,
                "leaks": [{"label": label, "text": text} for label, text in leaks],
                "overmasked": extra,
            }
        ],
    }


def write_pair(tmp_path: Path, off: dict[str, object], on: dict[str, object]) -> tuple[Path, Path]:
    paths = tmp_path / "off.json", tmp_path / "on.json"
    for path, data in zip(paths, (off, on), strict=True):
        path.write_text(json.dumps(data), encoding="utf-8")
    return paths


def test_detects_swapped_leaks_even_when_totals_are_equal(tmp_path: Path) -> None:
    off = report(False, [("PERSON", "Fake Alpha"), ("OTHER", "Fake Beta")])
    on = report(True, [("OTHER", "Fake Beta"), ("PERSON", "Fake Gamma")])
    result = compare_audits(*write_pair(tmp_path, off, on))
    assert result["delta"] == {"recovered": 1, "regressed": 1, "extra_masks": 0, "restored": 0}
    assert result["detection_seconds"] == {"pass_off": 1.0, "pass_on": 1.0}
    assert result["changes"] == [
        {
            "id": "sample",
            "group": "synthetic",
            "recovered": [("PERSON", "Fake Alpha")],
            "regressed": [("PERSON", "Fake Gamma")],
            "extra_masks": [],
            "restored": [],
        }
    ]


def test_compares_extra_masks_separately_from_recall(tmp_path: Path) -> None:
    off, on = report(False, [], ["Old readable fragment"]), report(True, [], ["New readable fragment"])
    result = compare_audits(*write_pair(tmp_path, off, on))
    assert result["delta"] == {"recovered": 0, "regressed": 0, "extra_masks": 1, "restored": 1}


@pytest.mark.parametrize("key", ["corpus_sha256", "model", "settings"])
def test_rejects_incompatible_experiments(tmp_path: Path, key: str) -> None:
    off, on = report(False, []), report(True, [])
    on[key] = {"name": "test-local", "digest": "different"} if key == "model" else "different"
    with pytest.raises(ValueError):
        compare_audits(*write_pair(tmp_path, off, on))


def test_rejects_other_settings_changes(tmp_path: Path) -> None:
    off, on = report(False, []), report(True, [])
    on["settings"] = {"llm_enabled": True, "llm_sensitive": True, "llm_redact": True}
    with pytest.raises(ValueError, match="settings"):
        compare_audits(*write_pair(tmp_path, off, on))


def test_rejects_wrong_pass_order(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="disabled first"):
        compare_audits(*write_pair(tmp_path, report(True, []), report(False, [])))


@pytest.mark.parametrize("failure", ["error", "roundtrip", "totals", "duplicate", "case_id", "metadata"])
def test_rejects_invalid_or_incomplete_cases(tmp_path: Path, failure: str) -> None:
    off, on = report(False, []), report(True, [])
    case = {
        "id": "sample",
        "group": "synthetic",
        "expected": 3,
        "masked": 3,
        "keep_total": 2,
        "roundtrip_ok": True,
        "leaks": [],
        "overmasked": [],
    }
    if failure == "error":
        case["error"] = "DetectorError"
    elif failure == "roundtrip":
        case["roundtrip_ok"] = False
    elif failure == "totals":
        case["masked"] = 2
    elif failure == "case_id":
        case["id"] = "other"
    elif failure == "metadata":
        case["group"] = "other"
    on["cases"] = [case, case] if failure == "duplicate" else [case]
    with pytest.raises(ValueError):
        compare_audits(*write_pair(tmp_path, off, on))
