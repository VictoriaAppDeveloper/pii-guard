from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
from starlette.testclient import TestClient

from pii_guard.config import Settings
from pii_guard.engine.lists import TermLists
from pii_guard.engine.pipeline import Pipeline
from pii_guard.proxy.app import create_app

EMAIL = "max.probe@example.com"


class Upstream:
    """Fake provider API: records what it received and echoes it back."""

    def __init__(self, stream: Callable[[dict[str, Any]], list[str]] | None = None) -> None:
        self.received: list[dict[str, Any]] = []
        self.headers: list[httpx.Headers] = []
        self.urls: list[httpx.URL] = []
        self._stream = stream

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.received.append(body)
        self.headers.append(request.headers)
        self.urls.append(request.url)
        user_text = json.dumps(body.get("messages", body.get("input")), ensure_ascii=False)
        if self._stream is not None:
            return httpx.Response(
                200, content="".join(self._stream(body)).encode(), headers={"content-type": "text/event-stream"}
            )
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json={"choices": [{"index": 0, "message": {"content": "echo " + user_text}}]})
        if "/responses" in request.url.path:
            return httpx.Response(
                200,
                json={"output": [{"type": "message", "content": [{"type": "output_text", "text": user_text}]}]},
            )
        return httpx.Response(200, json={"content": [{"type": "text", "text": "echo " + user_text}]})


def client(upstream: Upstream, **overrides: Any) -> TestClient:
    settings = Settings(cache_size=0, **overrides)
    app = create_app(
        settings, transport=httpx.MockTransport(upstream.handler), pipeline=Pipeline(settings, lists=TermLists())
    )
    return TestClient(app)


def test_anthropic_masks_request_and_unmasks_response() -> None:
    up = Upstream()
    with client(up) as c:
        r = c.post(
            "/anthropic/v1/messages",
            headers={"x-api-key": "test-key", "cookie": "drop-me"},
            json={"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": f"mail {EMAIL}"}]},
        )
    assert r.status_code == 200
    sent = json.dumps(up.received[0])
    assert EMAIL not in sent and "[EMAIL_" in sent
    assert EMAIL in r.json()["content"][0]["text"]
    assert up.headers[0]["x-api-key"] == "test-key"
    assert "cookie" not in up.headers[0]


def test_anthropic_thinking_untouched_and_tool_result_masked() -> None:
    up = Upstream()
    thinking = {"type": "thinking", "thinking": "I should inspect this locally.", "signature": "sig"}
    messages = [
        {
            "role": "assistant",
            "content": [thinking, {"type": "tool_use", "id": "t1", "name": "x", "input": {"q": EMAIL}}],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": f"found {EMAIL}"}]},
    ]
    with client(up) as c:
        c.post("/anthropic/v1/messages", json={"model": "m", "max_tokens": 1, "messages": messages})
    sent = up.received[0]["messages"]
    assert sent[0]["content"][0] == thinking
    assert EMAIL not in json.dumps(sent[0]["content"][1]) + json.dumps(sent[1])


def test_anthropic_stream_unmasks_split_placeholder() -> None:
    def ev(name: str, data: dict[str, Any]) -> str:
        return f"event: {name}\ndata: {json.dumps(data)}\n\n"

    def delta(text: str) -> str:
        return ev(
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        )

    def stream(body: dict[str, Any]) -> list[str]:
        token = body["messages"][0]["content"]  # the placeholder the upstream received
        start = {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
        return [
            ev("content_block_start", start),
            delta("hi " + token[:5]),
            delta(token[5:]),
            ev("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ]

    with client(Upstream(stream)) as c:
        r = c.post(
            "/anthropic/v1/messages",
            json={"model": "m", "max_tokens": 1, "stream": True, "messages": [{"role": "user", "content": EMAIL}]},
        )
    text = "".join(
        json.loads(line[6:])["delta"]["text"]
        for line in r.text.splitlines()
        if line.startswith("data: ") and "text_delta" in line
    )
    assert text == "hi " + EMAIL


def test_block_on_review_and_binary() -> None:
    up = Upstream()
    with client(up, proxy_block_on_review=True) as c:
        r = c.post(
            "/anthropic/v1/messages",
            json={"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": "server 10.1.2.3"}]},
        )
        assert r.status_code == 422
        assert r.json()["error"]["type"] == "pii_review_required"
        image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
        r = c.post(
            "/anthropic/v1/messages",
            json={"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": [image]}]},
        )
        assert r.status_code == 422
    assert up.received == []


def test_openai_tool_arguments_roundtrip() -> None:
    up = Upstream()
    args = json.dumps({"to": EMAIL})
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "send", "arguments": args}}],
        },
        {"role": "user", "content": f"again {EMAIL}"},
    ]
    with client(up) as c:
        r = c.post(
            "/openai/v1/chat/completions",
            headers={"authorization": "Bearer test"},
            json={"model": "m", "messages": messages},
        )
    assert EMAIL not in json.dumps(up.received[0])
    json.loads(up.received[0]["messages"][0]["tool_calls"][0]["function"]["arguments"])
    assert EMAIL in r.json()["choices"][0]["message"]["content"]


def test_legacy_function_call_stream_roundtrip() -> None:
    def stream(body: dict[str, Any]) -> list[str]:
        arguments = body["messages"][0]["function_call"]["arguments"]
        output = []
        for offset in range(0, len(arguments), 2):
            delta = {"function_call": {"arguments": arguments[offset : offset + 2]}}
            output.append("data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]}) + "\n\n")
        output.append('data: {"choices":[{"index":0,"delta":{},"finish_reason":"function_call"}]}\n\n')
        output.append("data: [DONE]\n\n")
        return output

    up = Upstream(stream)
    message = {"role": "assistant", "function_call": {"name": "lookup", "arguments": json.dumps({"to": EMAIL})}}
    with client(up) as c:
        response = c.post("/openai/v1/chat/completions", json={"model": "m", "messages": [message], "stream": True})
    fragments = [
        json.loads(line[6:])["choices"][0]["delta"].get("function_call", {}).get("arguments", "")
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]
    assert json.loads("".join(fragments)) == {"to": EMAIL}
    assert EMAIL not in json.dumps(up.received)
