from __future__ import annotations

import json
from pathlib import Path

import pytest

from pii_guard.config import Settings
from pii_guard.engine.pipeline import Pipeline
from pii_guard.evaluation import CaseFileError, evaluate, load_cases, render
from pii_guard.types import Label, Span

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


def test_reports_unlocated_quotes(tmp_path: Path) -> None:
    from pii_guard.config import Settings
    from pii_guard.engine.lists import TermLists
    from tests.test_pipeline import llm

    path = write(tmp_path, {"id": "c1", "text": "hello world", "pii": [], "keep": []})
    detector = llm([{"text": "Ghost Person", "type": "PERSON", "certainty": "certain"}])
    report = evaluate(Pipeline(Settings(cache_size=0), [detector], TermLists()), load_cases(path))
    assert report.unlocated == [("c1", "Ghost Person")]
    assert "NOT FOUND" in render(report)


class OneSpanDetector:
    """Deliberately find only one occurrence to exercise audit accounting."""

    name = "test"

    def __init__(self, start: int, end: int) -> None:
        self.start, self.end = start, end

    def detect(self, text: str) -> list[Span]:
        return [Span(self.start, self.end, Label.SECRET, 1.0, self.name)]


def test_leak_in_later_embedded_occurrence_is_counted(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        {
            "id": "repeat",
            "text": "FakeSecret prefixFakeSecretsuffix",
            "pii": [{"label": "SECRET", "text": "FakeSecret"}],
        },
    )
    pipeline = Pipeline(Settings(), detectors=[OneSpanDetector(0, 10)])
    report = evaluate(pipeline, load_cases(path))
    assert report.total["SECRET"] == 1
    assert report.found["SECRET"] == 0
    assert report.leaks == [("repeat", "SECRET", "FakeSecret")]


def test_overmask_in_later_occurrence_is_counted(tmp_path: Path) -> None:
    path = write(tmp_path, {"id": "repeat", "text": "ok prefixoksuffix", "keep": ["ok"]})
    pipeline = Pipeline(Settings(), detectors=[OneSpanDetector(9, 11)])
    report = evaluate(pipeline, load_cases(path))
    assert report.overmasked == [("repeat", "ok")]


def test_partial_secret_is_a_leak(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        {
            "id": "partial",
            "text": "password: Fake secret phrase",
            "pii": [{"label": "SECRET", "text": "Fake secret phrase"}],
        },
    )
    pipeline = Pipeline(Settings(), detectors=[OneSpanDetector(10, 14)])
    report = evaluate(pipeline, load_cases(path))
    assert report.found["SECRET"] == 0
    assert report.leaks == [("partial", "SECRET", "Fake secret phrase")]


def test_adversarial_corpus_is_well_formed() -> None:
    cases = load_cases(CASES.with_name("adversarial.jsonl"))
    assert len(cases) >= 250
    assert len({case.id for case in cases}) == len(cases)
    assert all(case.pii or case.keep for case in cases)
