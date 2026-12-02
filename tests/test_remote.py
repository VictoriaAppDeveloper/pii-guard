from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from pii_guard.cli import main
from pii_guard.config import Settings
from pii_guard.detectors.base import DetectorError
from pii_guard.detectors.llm import LlmDetector, parse_items
from pii_guard.engine.lists import TermLists
from pii_guard.engine.pipeline import Pipeline
from tests.test_pipeline import fake_ollama


@pytest.mark.parametrize(
    ("url", "model", "remote"),
    [
        ("http://127.0.0.1:11434", "gemma4:e2b", False),
        ("http://localhost:11434", "qwen3.5:4b", False),
        ("http://[::1]:11434", "gemma4:e2b", False),
        ("http://127.0.0.1:11434", "gemma4:31b-cloud", True),
        ("http://127.0.0.1:11434", "gemma4:cloud", True),
        ("https://ollama.com", "gemma4:31b", True),
        ("http://192.168.1.20:11434", "gemma4:e2b", True),
        ("http://127.0.0.1.example.com:11434", "gemma4:e2b", True),
        ("http://127.attacker.example:11434", "gemma4:e2b", True),
    ],
)
def test_remote_detection(url: str, model: str, remote: bool) -> None:
    assert Settings(ollama_url=url, ollama_model=model).llm_is_remote is remote


def test_cli_refuses_cloud_model_for_masking(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PII_GUARD_LLM", "1")
    monkeypatch.setenv("PII_GUARD_OLLAMA_MODEL", "gemma4:31b-cloud")
    source = tmp_path / "in.txt"
    source.write_text("hello", encoding="utf-8")
    assert main(["mask", str(source), "--vault", str(tmp_path / "v.json")]) == 2
    assert "remote" in capsys.readouterr().err
    assert not (tmp_path / "v.json").exists()


def test_cli_allows_cloud_for_eval_with_warning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PII_GUARD_LLM", "1")
    monkeypatch.setenv("PII_GUARD_OLLAMA_MODEL", "gemma4:31b-cloud")
    # The guard is under test, not Ollama: run the evaluation without detectors.
    monkeypatch.setattr("pii_guard.cli.Pipeline", lambda settings: Pipeline(settings, [], TermLists()))
    cases = tmp_path / "cases.jsonl"
    cases.write_text('{"id": "c1", "text": "hello", "pii": [], "keep": []}\n', encoding="utf-8")
    assert main(["eval", str(cases)]) == 0
    assert "fabricated data only" in capsys.readouterr().err


@pytest.mark.parametrize(
    "content",
    [
        '{"items": [{"text": "Anna", "type": "PERSON", "certainty": "certain"}]}',
        '```json\n{"items": [{"text": "Anna", "type": "PERSON", "certainty": "certain"}]}\n```',
        'Here you go: {"items": [{"text": "Anna", "type": "PERSON", "certainty": "certain"}]} Done.',
    ],
)
def test_parse_items_tolerates_wrapping(content: str) -> None:
    assert parse_items(content)[0]["text"] == "Anna"


@pytest.mark.parametrize(
    "content",
    ["no json here", '{"items": "nope"}', "[1, 2]", "{}", '{"items": [null]}', '{"items": [{"text": "Anna"}]}'],
)
def test_parse_items_rejects_garbage(content: str) -> None:
    with pytest.raises(ValueError):
        parse_items(content)


@pytest.mark.parametrize(
    "payload",
    [
        {"message": {"content": "{}"}},
        {"message": {"content": '{"items": [null]}'}},
        {"message": {"content": None}},
        {"message": {"content": '{"items": []}'}, "done_reason": "length"},
        {"message": {"content": '{"items": []}'}, "done": False},
        [],
    ],
)
def test_invalid_or_incomplete_detector_response_is_fatal(payload: Any) -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
    detector = LlmDetector("http://ollama.test", "m", 5.0, transport=transport)
    try:
        with pytest.raises(DetectorError):
            detector.detect("Example Name")
    finally:
        detector.close()


def test_unstructured_mode_omits_format_and_asks_for_json() -> None:
    seen: list[dict[str, Any]] = []
    LlmDetector("http://ollama.test", "m", 5.0, transport=fake_ollama([], seen), structured=False).detect("hi")
    assert "format" not in seen[0]
    assert "Answer with JSON only" in seen[0]["messages"][0]["content"]


def test_cli_reports_detector_failure_without_traceback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class Broken:
        name = "llm"

        def detect(self, text: str) -> list[Any]:
            raise DetectorError("Ollama call failed: 402 Payment Required")

    monkeypatch.setattr("pii_guard.cli.Pipeline", lambda settings: Pipeline(settings, [Broken()], TermLists()))
    source = tmp_path / "in.txt"
    source.write_text("hello", encoding="utf-8")
    assert main(["mask", str(source), "--vault", str(tmp_path / "v.json")]) == 3
    err = capsys.readouterr().err
    assert "nothing was masked" in err and "Traceback" not in err
    assert not (tmp_path / "v.json").exists()
