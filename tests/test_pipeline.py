from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from pii_guard.config import Settings
from pii_guard.detectors.base import DetectorError
from pii_guard.detectors.llm import LlmDetector
from pii_guard.detectors.regex import RegexDetector
from pii_guard.engine.lists import TermLists
from pii_guard.engine.pipeline import Pipeline
from pii_guard.service import mask_text
from pii_guard.types import Decision, Label
from pii_guard.vault import Vault


def fake_ollama(items: list[dict[str, Any]], seen: list[dict[str, Any]] | None = None) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps({"items": items})}})

    return httpx.MockTransport(handler)


def llm(items: list[dict[str, Any]], seen: list[dict[str, Any]] | None = None) -> LlmDetector:
    return LlmDetector("http://ollama.test", "test-model", 5.0, transport=fake_ollama(items, seen))


def test_llm_findings_located_and_hallucinations_dropped() -> None:
    text = "Встреча с Петром Сидоровым у его дома на ул. Вымышленной, 7."
    seen: list[dict[str, Any]] = []
    detector = llm(
        [
            {"text": "Петром Сидоровым", "type": "PERSON", "certainty": "certain"},
            {"text": "ул. Вымышленной, 7", "type": "ADDRESS", "certainty": "uncertain"},
            {"text": "Not in the text", "type": "PERSON", "certainty": "certain"},
        ],
        seen,
    )
    pipe = Pipeline(Settings(cache_size=0), [RegexDetector(), detector], TermLists())
    analysis = pipe.analyze(text)
    by_text = {f.text: f.decision for f in analysis.findings}
    assert by_text == {"Петром Сидоровым": Decision.MASK, "ул. Вымышленной, 7": Decision.REVIEW}
    assert seen[0]["format"]["type"] == "object"
    assert seen[0]["options"]["temperature"] == 0


def test_llm_failure_is_fatal_by_default() -> None:
    def down(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    detector = LlmDetector("http://ollama.test", "m", 1.0, transport=httpx.MockTransport(down))
    with pytest.raises(DetectorError):
        Pipeline(Settings(cache_size=0), [detector], TermLists()).analyze("some text")
    relaxed = Pipeline(Settings(cache_size=0, llm_required=False), [detector], TermLists())
    assert relaxed.analyze("some text").degraded == ["llm"]


def test_allow_and_deny_lists(tmp_path: Path) -> None:
    allow = tmp_path / "allow.txt"
    deny = tmp_path / "deny.txt"
    allow.write_text("support@example.com\n", encoding="utf-8")
    deny.write_text("# my nickname\nPERSON:Zork42\n", encoding="utf-8")
    pipe = Pipeline(Settings(cache_size=0), [RegexDetector()], TermLists.load(allow, deny))
    result = mask_text(pipe, Vault(), "Ask zork42 or support@example.com, cc a.b@example.com")
    assert "zork42" not in result.text.lower()
    assert "support@example.com" in result.text
    assert "a.b@example.com" not in result.text
    assert {f.label for f in result.findings} == {Label.PERSON, Label.EMAIL}


def test_merge_takes_union_of_overlaps() -> None:
    text = "Dear Anna Beispiel, hello"
    detector = llm(
        [
            {"text": "Anna", "type": "PERSON", "certainty": "uncertain"},
            {"text": "Anna Beispiel", "type": "PERSON", "certainty": "certain"},
        ]
    )
    findings = Pipeline(Settings(cache_size=0), [detector], TermLists()).analyze(text).findings
    assert [(f.text, f.decision) for f in findings] == [("Anna Beispiel", Decision.MASK)]


def test_cache_returns_same_result() -> None:
    calls: list[dict[str, Any]] = []
    pipe = Pipeline(Settings(), [llm([], calls)], TermLists())
    original = pipe.analyze("hello there")
    cached = pipe.analyze("hello there")
    assert len(calls) == 1
    assert not original.cache_hit
    assert cached.cache_hit
    assert cached.findings == original.findings


def test_llm_parallel_chunks_keep_offsets() -> None:
    names = [f"Testperson{i:02d} Fakename" for i in range(6)]
    text = " ".join(f"{name} " + "lorem ipsum " * 60 for name in names)

    def handler(request: httpx.Request) -> httpx.Response:
        chunk = json.loads(request.content)["messages"][1]["content"]
        items = [{"text": n, "type": "PERSON", "certainty": "certain"} for n in names if n in chunk]
        return httpx.Response(200, json={"message": {"content": json.dumps({"items": items})}})

    detector = LlmDetector("http://ollama.test", "m", 5.0, transport=httpx.MockTransport(handler), parallel=4)
    found = {text[s.start : s.end] for s in detector.detect(text)}
    detector.close()
    assert found == set(names)


def test_reason_requested_only_when_enabled() -> None:
    seen: list[dict[str, Any]] = []
    for reasons in (False, True):
        transport = fake_ollama([], seen)
        LlmDetector("http://ollama.test", "m", 5.0, transport=transport, reasons=reasons).detect("hello")
    props = [body["format"]["properties"]["items"]["items"]["properties"] for body in seen]
    assert "reason" not in props[0]
    assert "reason" in props[1]


def test_sensitive_pass_adds_facts_without_replacing_name_prompt() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        semantic = body["format"]["properties"]["items"]["items"]["properties"]["type"]["enum"] == ["OTHER"]
        item = {
            "text": "takes fictional medicine" if semantic else "Anna Test",
            "type": "OTHER" if semantic else "PERSON",
            "certainty": "certain",
        }
        return httpx.Response(200, json={"message": {"content": json.dumps({"items": [item]})}})

    detector = LlmDetector("http://ollama.test", "m", 5, transport=httpx.MockTransport(handler), sensitive=True)
    text = "Anna Test takes fictional medicine."
    spans = detector.detect(text)
    detector.close()
    assert len(seen) == 2
    assert "names of people" in seen[0]["messages"][0]["content"]
    assert "private facts" in seen[1]["messages"][0]["content"]
    assert {text[s.start : s.end] for s in spans} == {"Anna Test", "takes fictional medicine"}


def test_failed_sensitive_pass_does_not_return_partial_findings() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return (
            httpx.Response(200, json={"message": {"content": '{"items": []}'}}) if calls == 1 else httpx.Response(503)
        )

    detector = LlmDetector("http://ollama.test", "m", 5, transport=httpx.MockTransport(handler), sensitive=True)
    try:
        with pytest.raises(DetectorError):
            Pipeline(Settings(), [detector], TermLists()).analyze("A private statement")
    finally:
        detector.close()


@pytest.mark.parametrize(
    ("text", "value", "expected"),
    [("Public price 100 EUR", "100 EUR", False), ("My salary is 100 EUR", "100 EUR", True)],
)
def test_sensitive_pass_requires_context_for_bare_amounts(text: str, value: str, expected: bool) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        semantic = body["format"]["properties"]["items"]["items"]["properties"]["type"]["enum"] == ["OTHER"]
        items = [{"text": value, "type": "OTHER", "certainty": "certain"}] if semantic else []
        return httpx.Response(200, json={"message": {"content": json.dumps({"items": items})}})

    detector = LlmDetector("http://ollama.test", "m", 5, transport=httpx.MockTransport(handler), sensitive=True)
    try:
        assert bool(detector.detect(text)) is expected
    finally:
        detector.close()


def test_sensitive_pass_is_enabled_by_pipeline_and_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PII_GUARD_LLM_SENSITIVE", "0")
    assert not Settings.from_env().llm_sensitive
    assert Settings().llm_sensitive
