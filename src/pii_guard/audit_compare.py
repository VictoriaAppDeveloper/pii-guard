"""Compare synthetic audit reports with only the sensitive pass toggled."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path


def _object(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError("Expected string keys")
        result[key] = item
    return result


def _items(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError("Expected a JSON array")
    return list(value)


def _text(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("Expected a non-empty string")
    return value


def _count(case: dict[str, object], key: str) -> int:
    value = case[key]
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid {key} count")
    return value


def _cases(report: dict[str, object]) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    totals = Counter[str]()
    for value in _items(report["cases"]):
        case = _object(value)
        cid = _text(case["id"])
        if cid in result:
            raise ValueError(f"Duplicate case: {cid}")
        if "error" in case or case.get("roundtrip_ok") is not True:
            raise ValueError(f"Incomplete or failed case: {cid}")
        for key in ("expected", "masked", "keep_total"):
            totals[key] += _count(case, key)
        totals["leaks"] += len(_items(case["leaks"]))
        totals["overmasked"] += len(_items(case["overmasked"]))
        if _count(case, "masked") + len(_items(case["leaks"])) != _count(case, "expected"):
            raise ValueError(f"Inconsistent masking counts: {cid}")
        result[cid] = case
    recorded = _object(report["totals"])
    if not result:
        raise ValueError("Report has no cases")
    totals["cases"] = len(result)
    for key, count in totals.items():
        if _count(recorded, key) != count:
            raise ValueError(f"Inconsistent report total: {key}")
    if _count(recorded, "errors") or _count(recorded, "roundtrip_failures"):
        raise ValueError("Report contains detector or roundtrip errors")
    return result


def _leaks(case: dict[str, object]) -> Counter[tuple[str, str]]:
    result = Counter[tuple[str, str]]()
    for value in _items(case["leaks"]):
        item = _object(value)
        result[(_text(item["label"]), _text(item["text"]))] += 1
    return result


def _seconds(cases: dict[str, dict[str, object]]) -> float:
    total = 0.0
    for case in cases.values():
        value = case["seconds"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Invalid detection time")
        if not math.isfinite(value) or value < 0:
            raise ValueError("Invalid detection time")
        total += value
    return round(total, 4)


def compare_audits(before: Path, after: Path) -> dict[str, object]:
    """Compare pass-off with pass-on; reject mismatched or failed experiments.

    Output contains synthetic fragments from the reports. Do not use reports
    containing real personal data or credentials.
    """
    off, on = (_object(json.loads(path.read_text(encoding="utf-8"))) for path in (before, after))
    if any(report.get("report_format") == "public-summary-v1" for report in (off, on)):
        raise ValueError("Comparison requires detailed local reports generated with --include-sensitive")
    if off["mode"] != "regex+llm" or on["mode"] != "regex+llm":
        raise ValueError("Both reports must include the LLM")
    if _text(off["corpus_sha256"]) != _text(on["corpus_sha256"]):
        raise ValueError("Corpus hashes differ")
    off_model, on_model = _object(off["model"]), _object(on["model"])
    for key in ("name", "digest"):
        if _text(off_model[key]) != _text(on_model[key]):
            raise ValueError(f"Model {key} differs")
    settings_off, settings_on = _object(off["settings"]), _object(on["settings"])
    if settings_off.pop("llm_sensitive") is not False or settings_on.pop("llm_sensitive") is not True:
        raise ValueError("Expected sensitive pass disabled first and enabled second")
    if settings_off != settings_on or settings_off.get("llm_enabled") is not True:
        raise ValueError("Other detector settings differ")
    cases_off, cases_on = _cases(off), _cases(on)
    if cases_off.keys() != cases_on.keys():
        raise ValueError("Case IDs differ")
    changes: list[dict[str, object]] = []
    totals = Counter[str]()
    for cid, a in cases_off.items():
        b = cases_on[cid]
        if any(a[key] != b[key] for key in ("expected", "keep_total", "group")):
            raise ValueError(f"Case metadata differs: {cid}")
        leaks_a, leaks_b = _leaks(a), _leaks(b)
        keep_a = Counter(_text(v) for v in _items(a["overmasked"]))
        keep_b = Counter(_text(v) for v in _items(b["overmasked"]))
        recovered, regressed = sorted((leaks_a - leaks_b).elements()), sorted((leaks_b - leaks_a).elements())
        extra, restored = sorted((keep_b - keep_a).elements()), sorted((keep_a - keep_b).elements())
        counts = {
            "recovered": len(recovered),
            "regressed": len(regressed),
            "extra_masks": len(extra),
            "restored": len(restored),
        }
        totals.update(counts)
        if any(counts.values()):
            changes.append(
                {
                    "id": cid,
                    "group": a["group"],
                    "recovered": recovered,
                    "regressed": regressed,
                    "extra_masks": extra,
                    "restored": restored,
                }
            )
    return {
        "pass_off": off["totals"],
        "pass_on": on["totals"],
        "changes": changes,
        "delta": dict(totals),
        "detection_seconds": {"pass_off": _seconds(cases_off), "pass_on": _seconds(cases_on)},
    }
