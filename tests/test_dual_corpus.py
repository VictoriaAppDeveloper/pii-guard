"""Frozen synthetic holdout integrity checks; never load or run a model."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import TypedDict

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "examples/eval/dual-pass-test-v1.jsonl"
SENSITIVE = (
    "medical_condition",
    "medical_treatment",
    "personal_financial_situation",
    "indirect_personal_identifier",
)


class Gold(TypedDict):
    label: str
    text: str


class Row(TypedDict):
    id: str
    lang: str
    group: str
    text: str
    pii: list[Gold]
    keep: list[str]


def _rows(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _occurrences(text: str, fragment: str) -> list[tuple[int, int]]:
    return [(match.start(), match.end()) for match in re.finditer(re.escape(fragment), text)]


def test_fixed_balance_labels_and_case_identity() -> None:
    rows = _rows(CORPUS)
    assert len(rows) == 72
    assert len({row["id"] for row in rows}) == len({row["text"] for row in rows}) == 72
    assert Counter(row["lang"] for row in rows) == {"ru": 24, "en": 24, "pl": 24}
    assert Counter(gold["label"] for row in rows for gold in row["pii"]) == {"OTHER": 24, "PERSON": 6, "EMAIL": 6}
    for lang in ("ru", "en", "pl"):
        local = [row for row in rows if row["lang"] == lang]
        expected = {f"{kind}:{polarity}": 2 for kind in SENSITIVE for polarity in ("positive", "negative")}
        expected.update({"person:positive": 2, "email:positive": 2, "public_control:negative": 4})
        assert Counter(row["group"] for row in local) == expected
        assert sum(bool(row["pii"]) for row in local) == 12
        for row in local:
            kind, polarity = row["group"].split(":")
            assert bool(row["pii"]) == (polarity == "positive")
            if row["pii"]:
                expected_label = {"person": "PERSON", "email": "EMAIL"}.get(kind, "OTHER")
                assert [gold["label"] for gold in row["pii"]] == [expected_label]


def test_gold_width_and_every_keep_occurrence_are_disjoint() -> None:
    for row in _rows(CORPUS):
        assert row["keep"]
        if not row["pii"]:
            assert row["keep"] == [row["text"]]
        gold_ranges = []
        for gold in row["pii"]:
            # Count punctuation separately: stricter than whitespace words and suitable for max_width=8.
            assert 1 <= len(re.findall(r"\w+|[^\w\s]", gold["text"])) <= 8
            found = _occurrences(row["text"], gold["text"])
            assert found
            gold_ranges.extend(found)
            if gold["label"] == "EMAIL":
                assert gold["text"].split("@")[-1] in {"example.org", "example.net"}
        for keep in row["keep"]:
            assert keep
            keep_ranges = _occurrences(row["text"], keep)
            assert keep_ranges
            assert all(end <= start2 or end2 <= start for start, end in gold_ranges for start2, end2 in keep_ranges)
        if row["pii"]:
            assert row["text"].endswith(row["keep"][-1])
            assert row["text"].rfind(row["keep"][-1]) >= max(end for _, end in gold_ranges)


def test_repeated_names_have_safe_text_between_and_after() -> None:
    for lang in ("ru", "en", "pl"):
        people = [row for row in _rows(CORPUS) if row["lang"] == lang and row["group"] == "person:positive"]
        assert sorted(row["text"].count(row["pii"][0]["text"]) for row in people) == [1, 2]
        repeated = next(row for row in people if row["text"].count(row["pii"][0]["text"]) == 2)
        first, second = _occurrences(repeated["text"], repeated["pii"][0]["text"])
        assert len(repeated["pii"]) == 1  # The evaluator must require both occurrences from one gold item.
        assert len(repeated["keep"]) == 2
        middle_start = repeated["text"].index(repeated["keep"][0])
        assert first[1] < middle_start < second[0]
        assert middle_start + len(repeated["keep"][0]) < second[0]


def test_no_reused_text_or_positive_value_from_prior_corpora() -> None:
    rows = _rows(CORPUS)
    prior_paths = sorted(path for path in (ROOT / "examples").rglob("*.jsonl") if path != CORPUS)
    assert any("pilot-v1/train.jsonl" in path.as_posix() for path in prior_paths)
    current_texts = {row["text"].casefold() for row in rows}
    current_gold = {gold["text"].casefold() for row in rows for gold in row["pii"]}
    assert len(current_gold) == 36
    for path in prior_paths:
        for old in _rows(path):
            assert old["text"].casefold() not in current_texts, path
            assert all(value not in old["text"].casefold() for value in current_gold), path
            for gold in old.get("pii", []):
                assert gold["text"].casefold() not in current_gold, path


def test_frozen_corpus_bytes() -> None:
    assert (
        hashlib.sha256(CORPUS.read_bytes()).hexdigest()
        == "fe367867499431e0e2730653c9bd84323234cb49331fc966955bb6cd7c7d4302"
    )
