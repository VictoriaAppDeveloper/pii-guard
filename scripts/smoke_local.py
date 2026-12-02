"""Exercise the real local detector and both proxy protocols without cloud requests.

Run from the repository: uv run python scripts/smoke_local.py
All values below are fabricated. The provider is an in-process MockTransport.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
from starlette.testclient import TestClient

from pii_guard.config import DEFAULT_OLLAMA_MODEL, Settings
from pii_guard.proxy.app import create_app

TEXT = "Контакт: Анна Примерова; email: anna.probe@example.com; телефон: +44 20 7946 0958."
CODEX_TEXT = "иван иванович купил себе шевроле"
FRAGMENTS = ("Анна Примерова", "anna.probe@example.com", "+44 20 7946 0958", "иван иванович")


def provider(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    encoded = json.dumps(body, ensure_ascii=False)
    if any(fragment in encoded for fragment in FRAGMENTS):
        raise RuntimeError("A fabricated personal value reached the simulated provider")
    anthropic = request.url.path.endswith("/messages")
    masked = body["messages"][0]["content"] if anthropic else body["input"]
    if isinstance(masked, list):
        if request.headers.get("x-openai-internal-codex-responses-lite") != "true":
            raise RuntimeError("The Responses Lite protocol header was not forwarded")
        masked = masked[-1]["content"][0]["text"]
    if body.get("stream"):
        events: list[dict[str, Any]] = []
        if anthropic:
            events.append({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
        for offset in range(0, len(masked), 3):
            chunk = masked[offset : offset + 3]
            events.append(
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": chunk}}
                if anthropic
                else {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": chunk}
            )
        events.append(
            {"type": "content_block_stop", "index": 0}
            if anthropic
            else {"type": "response.completed", "response": {"output": []}}
        )
        data = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
        return httpx.Response(200, text=data, headers={"content-type": "text/event-stream"})
    payload = (
        {"content": [{"type": "text", "text": masked}]}
        if anthropic
        else {"output": [{"type": "message", "content": [{"type": "output_text", "text": masked}]}]}
    )
    return httpx.Response(200, json=payload)


def main() -> None:
    # Deliberately ignore environment overrides: this smoke test only sends fabricated
    # text to loopback Ollama, using the project's default local model.
    settings = Settings(llm_enabled=True)
    app = create_app(settings, transport=httpx.MockTransport(provider))
    with TestClient(app) as client:
        for anthropic, lite in ((True, False), (False, False), (False, True)):
            for stream in (False, True):
                expected = CODEX_TEXT if lite else TEXT
                body: dict[str, Any] = {"model": "simulated-provider", "stream": stream}
                headers = {}
                if anthropic:
                    path = "/anthropic/v1/messages"
                    body.update(max_tokens=100, messages=[{"role": "user", "content": TEXT}])
                else:
                    path = "/openai/v1/responses"
                    body["input"] = TEXT
                    if lite:
                        headers["x-openai-internal-codex-responses-lite"] = "true"
                        body["input"] = [
                            {
                                "type": "additional_tools",
                                "role": "developer",
                                "tools": [{"type": "function", "name": "echo", "description": CODEX_TEXT}],
                            },
                            {"type": "configuration_update", "reasoning": {"effort": "high"}},
                            {
                                "type": "message",
                                "role": "user",
                                "content": [{"type": "input_text", "text": CODEX_TEXT}],
                            },
                        ]
                response = client.post(path, json=body, headers=headers)
                response.raise_for_status()
                if stream:
                    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
                    restored = "".join(
                        event["delta"]["text"] if anthropic else event["delta"]
                        for event in events
                        if event["type"] == ("content_block_delta" if anthropic else "response.output_text.delta")
                    )
                else:
                    payload = response.json()
                    restored = (
                        payload["content"][0]["text"] if anthropic else payload["output"][0]["content"][0]["text"]
                    )
                if restored != expected:
                    raise RuntimeError("The simulated response did not restore the original text")
    print(json.dumps({"status": "passed", "model": DEFAULT_OLLAMA_MODEL, "cases": 6, "cloud_requests": 0}))


if __name__ == "__main__":
    main()
