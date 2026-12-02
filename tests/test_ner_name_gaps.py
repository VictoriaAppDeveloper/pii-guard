"""Conservative completion of synthetic partial name predictions."""

from __future__ import annotations

from typing import Any

import pytest

from pii_guard.detectors import ner
from pii_guard.detectors.ner import NerDetector
from pii_guard.types import Label, Span


def flanks(text: str, first: str, last: str) -> list[Span]:
    """Return explicit fake first and last name predictions."""
    start = text.index(first)
    end_start = text.index(last)
    return [
        Span(start, start + len(first), Label.PERSON, 0.93, "ner", "first_name"),
        Span(end_start, end_start + len(last), Label.PERSON, 0.81, "ner", "last_name"),
    ]


@pytest.mark.parametrize(
    "first,middle,last",
    [
        ("Таисии", "Платоновне", "Берестолугиной"),
        ("Mirabel", "Fable", "Cloudmere"),
        ("Mirabeli", "Żelisławy", "Chmurolaskiej"),
    ],
)
def test_completes_one_titlecase_middle_with_minimum_confidence(first: str, middle: str, last: str) -> None:
    text = f"For {first} {middle} {last}, continue."
    original = flanks(text, first, last)
    detector = NerDetector("unused", 0.5)
    completed = detector._bridge_split_names(text, list(reversed(original)))
    assert completed == [Span(original[0].start, original[1].end, Label.PERSON, 0.81, "ner", "split_first_last_name")]
    assert text[completed[0].start : completed[0].end] == f"{first} {middle} {last}"


@pytest.mark.parametrize(
    "gap",
    [
        " and ",
        " fable ",
        " FABLE ",
        " Fable2 ",
        " Fable\n ",
        "\r Fable ",
        " Fable Other ",
        " Fable, ",
        " Fable-Other ",
        " ",
        "Fable ",
        " Fable",
        " A ",
        " " + "A" + "b" * 64 + " ",
    ],
)
def test_rejects_strong_bridge_for_ambiguous_or_non_word_gaps(gap: str) -> None:
    text = f"Mirabel{gap}Cloudmere"
    completed = NerDetector("unused", 0.5)._bridge_split_names(text, flanks(text, "Mirabel", "Cloudmere"))
    # These cases have a clear adjacent surname despite lacking a valid middle bridge.
    end = len("Mirabel Cloudmere") if gap == " " else len("Mirabel Fable")
    expected = (
        [Span(0, end, Label.PERSON, 0.93, "ner", "first_name_with_adjacent_surname")]
        if gap in {" ", " Fable, ", " Fable\n "}
        else []
    )
    assert completed == expected


@pytest.mark.parametrize("first,last", [("mirabel", "Cloudmere"), ("Mirabel", "CLOUDMERE"), ("Mira-Bel", "Cloudmere")])
def test_requires_single_titlecase_endpoint_words(first: str, last: str) -> None:
    text = f"{first} Fable {last}"
    completed = NerDetector("unused", 0.5)._bridge_split_names(text, flanks(text, first, last))
    expected = (
        [Span(0, len("Mirabel Fable"), Label.PERSON, 0.93, "ner", "first_name_with_adjacent_surname")]
        if first == "Mirabel" and last == "CLOUDMERE"
        else []
    )
    assert completed == expected


@pytest.mark.parametrize(
    "label,first_reason,last_reason",
    [
        (Label.OTHER, "first_name", "last_name"),
        (Label.PERSON, "person", "last_name"),
        (Label.PERSON, "first_name", "full_name"),
        (Label.PERSON, "last_name", "first_name"),
    ],
)
def test_requires_person_and_exact_first_last_raw_reasons(label: Label, first_reason: str, last_reason: str) -> None:
    text = "Mirabel Fable Cloudmere"
    spans = flanks(text, "Mirabel", "Cloudmere")
    spans = [
        Span(span.start, span.end, label, span.score, span.source, reason)
        for span, reason in zip(spans, (first_reason, last_reason), strict=True)
    ]
    completed = NerDetector("unused", 0.5)._bridge_split_names(text, spans)
    assert completed == []


def test_only_adjacent_nonoverlapping_eligible_spans_are_completed() -> None:
    text = "Mirabel Fable Cloudmere"
    spans = flanks(text, "Mirabel", "Cloudmere")
    spans.append(Span(8, 13, Label.PERSON, 0.9, "ner", "first_name"))
    completed = NerDetector("unused", 0.5)._bridge_split_names(text, spans)
    assert not any(span.reason == "split_first_last_name" for span in completed)
    spans = [spans[0], Span(6, len(text), Label.PERSON, 0.9, "ner", "last_name")]
    completed = NerDetector("unused", 0.5)._bridge_split_names(text, spans)
    assert not any(span.reason == "split_first_last_name" for span in completed)


def test_extract_retains_only_original_spans_and_helper_bridges_across_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    text = "Mirabel Fable Cloudmere"
    detector = NerDetector("unused", 0.5)
    monkeypatch.setattr(ner, "chunks", lambda *_: [(0, "Mirabel"), (14, "Cloudmere")])

    class FakeModel:
        def extract_entities(self, chunk: str, schema: object, **kwargs: object) -> dict[str, Any]:
            reason = "first_name" if chunk == "Mirabel" else "last_name"
            return {"entities": {reason: [{"text": chunk, "start": 0, "confidence": 0.9}]}}

    spans = detector._extract(text, FakeModel())
    original = flanks(text, "Mirabel", "Cloudmere")
    assert [(span.start, span.end, span.reason) for span in spans] == [
        (span.start, span.end, span.reason) for span in original
    ]
    assert detector._bridge_split_names(text, spans) == [
        Span(0, len(text), Label.PERSON, 0.9, "ner", "split_first_last_name")
    ]


@pytest.mark.parametrize(
    "first,last,separator,tail",
    [
        ("Таисия", "Берестолугина", " ", " ждёт."),
        ("Mirabel", "Cloudmere", "\t", ". NextSentence begins."),
        ("Miłosz", "Chmurowy", " ", " czeka."),
        ("Mirabel", "Cloudmere", " ", ""),
    ],
)
def test_completes_adjacent_surname_from_only_first_name_prediction(
    first: str, last: str, separator: str, tail: str
) -> None:
    text = f"Example: {first}{separator}{last}{tail}"
    start = text.index(first)
    detector = NerDetector("unused", 0.5)

    class FirstNameModel:
        def extract_entities(self, chunk: str, schema: object, **kwargs: object) -> dict[str, Any]:
            return {"entities": {"first_name": [{"text": first, "start": start, "confidence": 0.584}]}}

    raw = detector._extract(text, FirstNameModel())
    original = list(raw)
    assert raw == [Span(start, start + len(first), Label.PERSON, 0.584, "ner", "first_name")]
    detector.name = "custom-ner"
    assert detector._bridge_split_names(text, raw) == [
        Span(
            start,
            start + len(first + separator + last),
            Label.PERSON,
            0.584,
            "custom-ner",
            "first_name_with_adjacent_surname",
        )
    ]
    assert raw == original


@pytest.mark.parametrize(
    "prefix,first,tail",
    [
        ("", "mirabel", " Cloudmere"),
        ("", "MIRABEL", " Cloudmere"),
        ("", "M", " Cloudmere"),
        ("", "M" + "i" * 64, " Cloudmere"),
        ("", "Mira-Bel", " Cloudmere"),
        ("", "Mirabel", " cloudmere"),
        ("", "Mirabel", " CLOUDMERE"),
        ("", "Mirabel", " and Cloudmere"),
        ("", "Mirabel", " C"),
        ("", "Mirabel", " C" + "l" * 64),
        ("", "Mirabel", " Cloudmere2"),
        ("", "Mirabel", " Cloudmere_"),
        ("", "Mirabel", " Cloudmere-Other"),
        ("", "Mirabel", " Cloudmere'Other"),
        ("", "Mirabel", " Cloudmere’Other"),
        ("", "Mirabel", " Cloudmere\u0301"),
        ("", "Mirabel", " Cloudmere Other"),
        ("", "Mirabel", " Cloudmere Other More"),
        ("", "Mirabel", ", Cloudmere"),
        ("", "Mirabel", "-Cloudmere"),
        ("", "Mirabel", "\nCloudmere"),
        ("", "Mirabel", " \r Cloudmere"),
        ("", "Mirabel", "\u0301 Cloudmere"),
        ("", "Mirabel", ""),
        ("", "Mirabel", "   "),
        ("Prefix-", "Mirabel", " Cloudmere"),
        ("Prefix'", "Mirabel", " Cloudmere"),
        ("Prefix", "Mirabel", " Cloudmere"),
        ("\u0301", "Mirabel", " Cloudmere"),
    ],
)
def test_adjacent_surname_rejects_ambiguous_or_partial_words(prefix: str, first: str, tail: str) -> None:
    text = prefix + first + tail
    raw = [Span(len(prefix), len(prefix + first), Label.PERSON, 0.7, "ner", "first_name")]
    assert NerDetector("unused", 0.5)._bridge_split_names(text, raw) == []


@pytest.mark.parametrize(
    "label,reason", [(Label.OTHER, "first_name"), (Label.PERSON, "person"), (Label.PERSON, "full_name")]
)
def test_adjacent_surname_requires_explicit_person_first_name(label: Label, reason: str) -> None:
    text = "Mirabel Cloudmere"
    raw = [Span(0, 7, label, 0.7, "ner", reason)]
    assert NerDetector("unused", 0.5)._bridge_split_names(text, raw) == []


def test_adjacent_surname_deduplicates_first_predictions_and_rejects_overlapping_firsts() -> None:
    text = "Mirabel Cloudmere"
    first = Span(0, 7, Label.PERSON, 0.7, "ner", "first_name")
    detector = NerDetector("unused", 0.5)
    assert len(detector._bridge_split_names(text, [first, first])) == 1
    overlap = Span(4, 7, Label.PERSON, 0.8, "ner", "first_name")
    assert detector._bridge_split_names(text, [first, overlap]) == []


@pytest.mark.parametrize(
    "prefix,suffix",
    [
        ("Other-", ""),
        ("Other'", ""),
        ("Other’", ""),
        ("Other", ""),
        ("\u0301", ""),
        ("", "-Other"),
        ("", "'Other"),
        ("", "’Other"),
        ("", "2"),
        ("", "_"),
        ("", "\u0301"),
    ],
)
def test_strong_bridge_rejects_partial_outer_endpoint_words(prefix: str, suffix: str) -> None:
    text = prefix + "Mirabel Fable Cloudmere" + suffix
    raw = flanks(text, "Mirabel", "Cloudmere")
    assert NerDetector("unused", 0.5)._bridge_split_names(text, raw) == []
