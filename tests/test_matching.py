from __future__ import annotations

import pytest

from pii_guard.config import Settings
from pii_guard.detectors.matching import expand_to_words, fold, locate_approx
from pii_guard.engine.lists import TermLists
from pii_guard.engine.pipeline import Pipeline
from pii_guard.types import Decision
from tests.test_pipeline import llm


def spans(text: str, fragment: str) -> list[str]:
    return [text[s:e] for s, e in locate_approx(text, fragment)]


def test_fold() -> None:
    assert fold("Мария Иванова") == "mariya ivanova"
    assert fold("Müller-Lüdenscheidt") == "muller-ludenscheidt"
    assert fold("Іван Петренко") == "ivan petrenko"


@pytest.mark.parametrize(
    ("text", "fragment", "expected"),
    [
        ("Звонила Мария Иванова вчера", "Maria Ivanova", "Мария Иванова"),
        ("Herr Jürgen Müller kommt", "Jurgen Muller", "Jürgen Müller"),
        ("Contact JEAN DUPONT today", "Jean Dupont", "JEAN DUPONT"),
        ("тел. +7 (912) 345-67-89, звоните", "+79123456789", "+7 (912) 345-67-89"),
        ("Ivanova, Maria", "Ivanova Maria", "Ivanova, Maria"),
    ],
)
def test_finds_distorted_quotes(text: str, fragment: str, expected: str) -> None:
    assert spans(text, fragment) == [expected]


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("Звонила Мария Иванова вчера", "John Smith"),  # hallucination
        ("Звонила Мария Иванова вчера", "Maria"),  # partial name alone: one short-ish token... still >= 4
        ("Order 1234567890123 shipped", "123456"),  # a piece of a longer number
        ("de la Cruz and van Dyke", "de van"),  # only short tokens
        ("Ivan went home. Later, Petrov left", "Ivan Petrov"),  # tokens far apart
    ],
)
def test_rejects_weak_matches(text: str, fragment: str) -> None:
    found = spans(text, fragment)
    if fragment == "Maria":
        assert found == ["Мария"]  # a single solid token is allowed, but only that token
    else:
        assert found == []


def test_expand_to_words() -> None:
    text = "Письмо от Петрова пришло"
    start = text.index("Петров")
    assert text[slice(*expand_to_words(text, start, start + 6))] == "Петрова"
    email = "mail a.b@example.org now"
    s = email.index("a.b")
    assert expand_to_words(email, s, s + len("a.b@example.org")) == (s, s + len("a.b@example.org"))


def test_pipeline_sends_approx_matches_to_review() -> None:
    text = "Звонила Мария Иванова вчера, номер не оставила."
    detector = llm(
        [
            {"text": "Maria Ivanova", "type": "PERSON", "certainty": "certain"},
            {"text": "Ivan Ivanovich Nobody", "type": "PERSON", "certainty": "certain"},
        ]
    )
    findings = Pipeline(Settings(cache_size=0), [detector], TermLists()).analyze(text).findings
    assert [(f.text, f.decision) for f in findings] == [("Мария Иванова", Decision.REVIEW)]
    assert "approximate" in findings[0].reason


def test_pipeline_expands_partial_word() -> None:
    text = "Письмо от Петрова пришло"
    detector = llm([{"text": "Петров", "type": "PERSON", "certainty": "certain"}])
    findings = Pipeline(Settings(cache_size=0), [detector], TermLists()).analyze(text).findings
    assert [f.text for f in findings] == ["Петрова"]


@pytest.mark.parametrize(
    ("text", "fragment", "expected"),
    [
        ("напиши маме Ольге Петровне, что", "Ольга Петровна", ["Ольге Петровне"]),
        ("z Janem Kowalskim pod", "Jan Kowalski", ["Janem Kowalskim"]),
        ("Я передал Марии Ивановой документы", "Мария Иванова", ["Марии Ивановой"]),
        ("прошу Оксані Шевчук", "Оксана Шевчук", ["Оксані Шевчук"]),
        ("Звонила Марина Петрова", "Мария Иванова", []),  # different people
        ("Звонила Мария", "Марина", []),  # single words get no ending tolerance
    ],
)
def test_inflected_names(text: str, fragment: str, expected: list[str]) -> None:
    assert spans(text, fragment) == expected


def test_other_case_of_exactly_quoted_name_goes_to_review() -> None:
    text = "Звонила Мария Иванова. Я передал Марии Ивановой документы."
    detector = llm([{"text": "Мария Иванова", "type": "PERSON", "certainty": "certain"}])
    findings = Pipeline(Settings(cache_size=0), [detector], TermLists()).analyze(text).findings
    assert [(f.text, f.decision) for f in findings] == [
        ("Мария Иванова", Decision.MASK),
        ("Марии Ивановой", Decision.REVIEW),
    ]
