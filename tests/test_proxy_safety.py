from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from starlette.testclient import TestClient

from pii_guard.config import ConfigError, Settings
from pii_guard.detectors.base import DetectorError
from pii_guard.engine.lists import TermLists
from pii_guard.engine.pipeline import Pipeline
from pii_guard.proxy.app import create_app
from tests.test_proxy import EMAIL, Upstream, client


@pytest.mark.parametrize("endpoint", ["/anthropic/v1/messages", "/openai/v1/chat/completions"])
def test_tool_descriptions_metadata_and_json_keys_are_masked(endpoint: str) -> None:
    up = Upstream()
    body = {
        "model": "m",
        "max_tokens": 10,
        "messages": [{"role": "user", "content": "hello"}],
        "metadata": {EMAIL: EMAIL},
        "tools": [{"name": "lookup", "description": EMAIL, "input_schema": {"type": "object"}}],
    }
    with client(up) as c:
        response = c.post(endpoint, json=body)
    assert response.status_code == 200
    assert EMAIL not in json.dumps(up.received)


def test_document_title_and_context_are_masked() -> None:
    up = Upstream()
    block = {"type": "document", "title": EMAIL, "context": EMAIL, "source": {"type": "text", "data": EMAIL}}
    with client(up) as c:
        response = c.post("/anthropic/v1/messages", json={"messages": [{"role": "user", "content": [block]}]})
    assert response.status_code == 200
    assert EMAIL not in json.dumps(up.received)


def test_signed_plaintext_with_pii_is_blocked() -> None:
    up = Upstream()
    block = {"type": "thinking", "thinking": EMAIL, "signature": "signed"}
    with client(up) as c:
        response = c.post("/anthropic/v1/messages", json={"messages": [{"role": "assistant", "content": [block]}]})
    assert response.status_code == 422
    assert response.json()["error"]["type"] == "pii_unsupported_content"
    assert EMAIL not in response.text
    assert not up.received


@pytest.mark.parametrize("endpoint", ["/anthropic/v1/messages", "/openai/v1/chat/completions"])
@pytest.mark.parametrize("messages", [{}, [None], [{"content": 42}], [{"content": [None]}]])
def test_malformed_messages_fail_before_upstream(endpoint: str, messages: Any) -> None:
    up = Upstream()
    with client(up) as c:
        response = c.post(endpoint, json={"messages": messages})
    assert response.status_code == 400
    assert not up.received


@pytest.mark.parametrize("endpoint", ["/anthropic/v1/messages", "/openai/v1/chat/completions"])
def test_unknown_content_blocks_fail_closed(endpoint: str) -> None:
    up = Upstream()
    with client(up) as c:
        response = c.post(endpoint, json={"messages": [{"role": "user", "content": [{"type": "new_attachment"}]}]})
    assert response.status_code == 422
    assert not up.received


@pytest.mark.parametrize("length", ["oops", "-1"])
def test_invalid_content_length_returns_400(length: str) -> None:
    up = Upstream()
    with client(up) as c:
        response = c.post("/openai/v1/responses", content=b"{}", headers={"content-length": length})
    assert response.status_code == 400
    assert not up.received


def test_oversized_body_without_content_length_returns_413(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("pii_guard.proxy.app.MAX_BODY_BYTES", 32)
    up = Upstream()
    with client(up) as c:
        response = c.post("/openai/v1/responses", content=iter([b'{"input":"', b"x" * 100, b'"}']))
    assert response.status_code == 413
    assert not up.received


def test_detector_failure_is_not_forwarded_or_logged_with_pii(caplog: pytest.LogCaptureFixture) -> None:
    class Broken:
        name = "llm"

        def detect(self, text: str) -> list[Any]:
            raise DetectorError(f"detector exception containing {EMAIL}")

    up = Upstream()
    settings = Settings(cache_size=0)
    app = create_app(settings, httpx.MockTransport(up.handler), Pipeline(settings, [Broken()], TermLists()))
    with TestClient(app) as c:
        response = c.post("/openai/v1/responses", json={"model": "m", "input": EMAIL})
    assert response.status_code == 503
    assert EMAIL not in response.text + caplog.text
    assert not up.received


def test_direct_app_creation_refuses_remote_detector() -> None:
    with pytest.raises(ConfigError):
        create_app(Settings(llm_enabled=True, ollama_url="http://127.0.0.1.attacker.example"))


@pytest.mark.parametrize("path", ["/openai/v1/files", "/openai/v1/responses/resp_123", "/anthropic/v1/other"])
def test_unknown_endpoints_are_not_forwarded(path: str) -> None:
    up = Upstream()
    with client(up) as c:
        response = c.post(path, json={"input": EMAIL})
    assert response.status_code == 404
    assert not up.received
