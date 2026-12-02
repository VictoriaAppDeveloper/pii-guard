"""Validate the frozen synthetic credential holdout without running detectors."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import TypedDict

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "examples/eval/credential-prose-v1.jsonl"
MANIFEST = ROOT / "examples/eval/reports/credential-prose-v1-corpus.json"
CORPUS_SHA256 = "222ce5a34d73ac6183965a2e117e247e1c1400ee0b6963dfe71a03da61271824"
MANIFEST_SHA256 = "6324f17fb31f5f63fef5d6a8ad561f9c71836de731521467b6a305b9f34fb001"


class Gold(TypedDict):
    label: str
    text: str
    start: int
    end: int
    entity_type: str


class Row(TypedDict):
    id: str
    lang: str
    group: str
    text: str
    pii: list[Gold]
    keep: list[str]


def _rows(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_frozen_bytes_and_source_provenance() -> None:
    assert hashlib.sha256(CORPUS.read_bytes()).hexdigest() == CORPUS_SHA256
    assert hashlib.sha256(MANIFEST.read_bytes()).hexdigest() == MANIFEST_SHA256
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["sha256"] == CORPUS_SHA256
    assert manifest["corpus"] == CORPUS.relative_to(ROOT).as_posix()
    provenance = manifest["source_provenance"]
    assert provenance["models_run"] is False
    assert provenance["training_use"] is False
    assert len(provenance["prior_corpora"]) == 19
    for source in provenance["prior_corpora"]:
        assert hashlib.sha256((ROOT / source["path"]).read_bytes()).hexdigest() == source["sha256"]


def test_unique_balanced_cases_and_groups() -> None:
    rows = _rows(CORPUS)
    assert len(rows) == len({row["id"] for row in rows}) == len({row["text"] for row in rows}) == 24
    assert Counter(row["lang"] for row in rows) == {"ru": 8, "en": 8, "pl": 8}
    assert Counter(gold["label"] for row in rows for gold in row["pii"]) == {"SECRET": 12}
    assert Counter(gold["entity_type"] for row in rows for gold in row["pii"]) == {"password": 7, "api_key": 5}
    for lang in ("ru", "en", "pl"):
        local = [row for row in rows if row["lang"] == lang]
        expected = {f"{kind}:negative": 1 for kind in ("definition", "adjective", "reference", "slogan")}
        expected.update({"password:positive": 3 if lang == "pl" else 2, "api_key:positive": 1 if lang == "pl" else 2})
        assert Counter(row["group"] for row in local) == expected
        assert sum(bool(row["pii"]) for row in local) == 4
        assert all(bool(row["pii"]) == row["group"].endswith(":positive") for row in local)


def test_exact_values_and_full_safe_text_partition() -> None:
    for row in _rows(CORPUS):
        text = row["text"]
        assert 1 <= len(text) <= 500
        if not row["pii"]:
            assert row["keep"] == [text]
            continue
        assert len(row["pii"]) == 1
        gold = row["pii"][0]
        start, end = gold["start"], gold["end"]
        assert 0 < start < end < len(text)
        assert text[start:end] == gold["text"]
        assert text.count(gold["text"]) == 1
        assert gold["entity_type"] == row["group"].split(":")[0]
        assert gold["text"] == gold["text"].strip()
        assert gold["text"][0] not in "\"'«„“"
        assert gold["text"][-1] not in "\"'»”.,;:"
        assert row["keep"] == [text[:start], text[end:]]
        assert all(row["keep"])
        assert row["keep"][0] + gold["text"] + row["keep"][1] == text


def test_no_reused_text_or_positive_value_from_other_source_corpora() -> None:
    rows = _rows(CORPUS)
    texts = {row["text"].casefold() for row in rows}
    values = {gold["text"].casefold() for row in rows for gold in row["pii"]}
    assert len(values) == 12
    sources = sorted(
        path
        for directory in (ROOT / "examples/eval", ROOT / "examples/train")
        for path in directory.rglob("*.jsonl")
        if path != CORPUS
    )
    assert len(sources) >= 19
    for path in sources:
        for old in _rows(path):
            assert old["text"].casefold() not in texts, path
            assert all(value not in old["text"].casefold() for value in values), path
            assert all(gold["text"].casefold() not in values for gold in old.get("pii", [])), path


def test_required_polish_fields_and_literal_value_styles() -> None:
    rows = _rows(CORPUS)
    positives = [row for row in rows if row["pii"]]
    assert any("Moje hasło:" in row["text"] for row in positives)
    assert any("Moje haslo =" in row["text"] for row in positives)
    assert any("Moje hasło to" in row["text"] for row in positives)
    for lang in ("ru", "en", "pl"):
        local = [row for row in positives if row["lang"] == lang]
        assert any(" " in row["pii"][0]["text"] for row in local)
        assert any(" " not in row["pii"][0]["text"] for row in local)
