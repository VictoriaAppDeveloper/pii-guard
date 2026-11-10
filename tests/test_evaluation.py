from __future__ import annotations

import json
from pathlib import Path

import pytest

from pii_guard.engine.pipeline import Pipeline
from pii_guard.evaluation import CaseFileError, evaluate, load_cases, render

CASES = Path(__file__).parent.parent / "examples" / "eval" / "cases.jsonl"


def write(tmp_path: Path, *cases: dict[str, object]) -> Path:
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases), encoding="utf-8")
    return path


def test_shipped_cases_are_well_formed() -> None:
    cases = load_cases(CASES)
    assert len(cases) >= 30
    assert len({c.id for c in cases}) == len(cases)


def test_counts_leaks_and_overmasking(tmp_path: Path, pipeline: Pipeline) -> None:
    path = write(
        tmp_path,
        {
            "id": "c1",
            "text": "Mail a.b@example.org from Anna Fake in Berlin",
            "pii": [{"label": "EMAIL", "text": "a.b@example.org"}, {"label": "PERSON", "text": "Anna Fake"}],
            "keep": ["Berlin"],
        },
    )
    report = evaluate(pipeline, load_cases(path))  # regex only: the name leaks
    assert report.found["EMAIL"] == 1
    assert report.leaks == [("c1", "PERSON", "Anna Fake")]
    assert report.overmasked == []
    assert "LEAKS" in render(report)


def test_rejects_fragment_missing_from_text(tmp_path: Path) -> None:
    path = write(tmp_path, {"id": "bad", "text": "hello", "pii": [{"label": "PERSON", "text": "Nobody"}]})
    with pytest.raises(CaseFileError):
        load_cases(path)
