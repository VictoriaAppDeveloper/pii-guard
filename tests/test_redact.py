from __future__ import annotations

import json
from typing import Any

import pytest

from pii_guard.config import ConfigError, Settings
from pii_guard.detectors.llm import LlmDetector
from pii_guard.detectors.regex import RegexDetector
from pii_guard.engine.lists import TermLists
from pii_guard.engine.pipeline import Pipeline
from pii_guard.engine.redact import redact
from pii_guard.types import Label, Span
from tests.test_pipeline import fake_ollama

TEXT = "Hi Erika Mustermann, mail erika@example.org or call +49 30 901820 today."


def regex_spans(text: str) -> list[Span]:
    return RegexDetector().detect(text)


def test_view_replaces_certain_spans_with_tags() -> None:
    view = redact(TEXT, regex_spans(TEXT), 0.7)
    assert view.text == "Hi Erika Mustermann, mail [EMAIL] or call [PHONE] today."


def test_mapping_back_to_original() -> None:
    view = redact(TEXT, regex_spans(TEXT), 0.7)
    name = view.text.index("Erika Mustermann")
    assert view.to_original(name, name + 16) == (3, 19)
    after = view.text.index("today")
    start, end = view.to_original(after, after + 5) or (0, 0)
    assert TEXT[start:end] == "today"
    tag = view.text.index("[EMAIL]")
    assert view.to_original(tag, tag + 7) is None  # the model echoed a tag


def test_span_across_tag_covers_value() -> None:
    view = redact(TEXT, regex_spans(TEXT), 0.7)
    start = view.text.index("mail")
    end = view.text.index(" or")
    s, e = view.to_original(start, end) or (0, 0)
    assert TEXT[s:e] == "mail erika@example.org"


def test_overlapping_and_low_score_spans() -> None:
    spans = [
        Span(3, 8, Label.PERSON, 0.9, "x"),
        Span(5, 19, Label.PERSON, 0.95, "y"),
        Span(26, 43, Label.EMAIL, 0.4, "z"),  # below threshold: stays visible
    ]
    view = redact(TEXT, spans, 0.7)
    assert view.text.startswith("Hi [PERSON], mail erika@example.org")


def test_no_spans_is_identity() -> None:
    view = redact("plain", [], 0.7)
    assert view.text == "plain"
    assert view.to_original(0, 5) == (0, 5)
    assert redact("", [], 0.7).text == ""


def test_llm_sees_redacted_text_and_maps_back() -> None:
    seen: list[dict[str, Any]] = []
    llm = LlmDetector(
        "http://ollama.test",
        "m",
        5.0,
        transport=fake_ollama([{"text": "Erika Mustermann", "type": "PERSON", "certainty": "certain"}], seen),
        keep_alive="30m",
        redact=True,
    )
    pipe = Pipeline(Settings(cache_size=0), [llm, RegexDetector()], TermLists())  # order must not matter
    found = {f.text: f.label for f in pipe.analyze(TEXT).findings}
    sent = seen[0]["messages"][1]["content"]
    assert "erika@example.org" not in sent and "[EMAIL]" in sent
    assert found["Erika Mustermann"] is Label.PERSON
    assert found["erika@example.org"] is Label.EMAIL
    assert seen[0]["keep_alive"] == "30m"


@pytest.mark.parametrize("value", ["30m", "1h", "-1", "300"])
def test_keep_alive_valid(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("PII_GUARD_OLLAMA_KEEP_ALIVE", value)
    assert Settings.from_env().ollama_keep_alive == value


def test_keep_alive_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PII_GUARD_OLLAMA_KEEP_ALIVE", "forever")
    with pytest.raises(ConfigError):
        Settings.from_env()


def test_keep_alive_omitted_by_default() -> None:
    seen: list[dict[str, Any]] = []
    LlmDetector("http://ollama.test", "m", 5.0, transport=fake_ollama([], seen)).detect("hello")
    assert "keep_alive" not in seen[0]
    assert json.dumps(seen[0])  # body stays serializable


def test_llm_sees_full_text_by_default() -> None:
    seen: list[dict[str, Any]] = []
    llm = LlmDetector("http://ollama.test", "m", 5.0, transport=fake_ollama([], seen))
    Pipeline(Settings(cache_size=0), [RegexDetector(), llm], TermLists()).analyze(TEXT)
    assert seen[0]["messages"][1]["content"] == f"<data>\n{TEXT}\n</data>"
    assert "replaced with tags" not in seen[0]["messages"][0]["content"]


def test_echoed_tags_are_dropped() -> None:
    items = [
        {"text": "[EMAIL]", "type": "EMAIL", "certainty": "certain"},
        {"text": "Erika Mustermann", "type": "PERSON", "certainty": "certain"},
    ]
    seen: list[dict[str, Any]] = []
    llm = LlmDetector("http://ollama.test", "m", 5.0, transport=fake_ollama(items, seen), redact=True)
    findings = Pipeline(Settings(cache_size=0), [RegexDetector(), llm], TermLists()).analyze(TEXT).findings
    assert "replaced with tags" in seen[0]["messages"][0]["content"]
    assert {f.text for f in findings} == {"Erika Mustermann", "erika@example.org", "+49 30 901820"}
