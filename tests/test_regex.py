from __future__ import annotations

import pytest

from pii_guard.detectors import validators as v
from pii_guard.detectors.regex import RegexDetector
from pii_guard.types import Label
from tests.conftest import inn10, snils

TEST_CARD = "4111 1111 1111 1111"  # public Visa test number
TEST_IBAN = "DE89 3704 0044 0532 0130 00"  # ISO 13616 example


def labels(text: str) -> dict[str, tuple[Label, float]]:
    best: dict[str, tuple[Label, float]] = {}
    for s in sorted(RegexDetector().detect(text), key=lambda s: s.score):
        best[text[s.start : s.end]] = (s.label, s.score)
    return best


def test_validators() -> None:
    assert v.luhn(TEST_CARD)
    assert not v.luhn("4111 1111 1111 1112")
    assert v.iban(TEST_IBAN)
    assert not v.iban("DE89 3704 0044 0532 0130 01")
    assert v.ru_inn(inn10("770123456"))
    assert v.ru_snils(snils("112233445"))
    assert not v.ip_address("127.0.0.1")


@pytest.mark.parametrize(
    ("text", "fragment", "label"),
    [
        ("пишите на ivan.testov@example.com", "ivan.testov@example.com", Label.EMAIL),
        ("Mail: müller@beispiel.de", "müller@beispiel.de", Label.EMAIL),
        ("карта " + TEST_CARD, TEST_CARD, Label.FINANCIAL),
        ("IBAN " + TEST_IBAN, TEST_IBAN, Label.FINANCIAL),
        ("тел. +7 912 345-67-89", "+7 912 345-67-89", Label.PHONE),
        ("Tel: +49 30 901820", "+49 30 901820", Label.PHONE),
        ("key=AKIAABCDEFGHIJKLMNOP", "AKIAABCDEFGHIJKLMNOP", Label.SECRET),
        ("password: hunter2hunter", "hunter2hunter", Label.SECRET),
        ("Authorization: Bearer abcdefghijklmnop1234", "abcdefghijklmnop1234", Label.SECRET),
        ("postgres://admin:s3cretpw@db.local/app", "admin:s3cretpw", Label.SECRET),
        ("File /home/jdoe/app/main.py, line 3", "jdoe", Label.USERNAME),
        ("client 8.8.4.4 connected", "8.8.4.4", Label.IP),
    ],
)
def test_detects(text: str, fragment: str, label: Label) -> None:
    found = labels(text)
    assert fragment in found, found
    assert found[fragment][0] is label


def test_context_raises_inn_score() -> None:
    value = inn10("770123456")
    assert labels(f"ИНН {value}")[value][1] >= 0.9
    assert labels(f"order {value}")[value][1] < 0.7


def test_snils_formatted() -> None:
    value = snils("112233445")
    assert labels(f"СНИЛС: {value}")[value][0] is Label.GOV_ID


@pytest.mark.parametrize(
    "text",
    [
        "version 1.2.3",
        "2026-11-10",
        "total 1500.00 EUR",
        "localhost 127.0.0.1",
        "2026-11-10 12:00:01 ERROR",
        "on 10.11.2026 15:30",
    ],
)
def test_no_false_positives(text: str) -> None:
    assert not [s for s in RegexDetector().detect(text) if s.score >= 0.7]
