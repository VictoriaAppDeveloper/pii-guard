from __future__ import annotations

import json
from typing import Any

import pytest

from pii_guard.proxy.responses import StreamTransformer
from pii_guard.vault import Vault
from tests.test_proxy import EMAIL, Upstream, client


def test_responses_masks_all_input_forms_and_metadata() -> None:
    up = Upstream()
    body = {
        "model": "test-model",
        "instructions": f"Contact {EMAIL}",
        "metadata": {"owner": EMAIL},
        "tools": [{"type": "function", "name": "notify", "description": EMAIL, "parameters": {"type": "object"}}],
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": EMAIL}]},
            {"type": "function_call", "call_id": "c1", "name": "notify", "arguments": json.dumps({EMAIL: EMAIL})},
            {"type": "function_call_output", "call_id": "c1", "output": EMAIL},
            {"type": "custom_tool_call", "call_id": "c2", "name": "patch", "input": EMAIL},
            {"type": "custom_tool_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": EMAIL}]},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": EMAIL}], "encrypted_content": "opaque"},
        ],
    }
    with client(up) as c:
        response = c.post("/openai/v1/responses", json=body, headers={"authorization": "Bearer test"})
    assert response.status_code == 200
    sent = up.received[0]
    assert EMAIL not in json.dumps(sent)
    assert "[EMAIL_" in json.dumps(sent)
    assert sent["input"][1]["call_id"] == "c1"
    assert sent["input"][-1]["encrypted_content"] == "opaque"
    assert sent["tools"][0]["name"] == "notify"
    json.loads(sent["input"][1]["arguments"])
    assert EMAIL in response.json()["output"][0]["content"][0]["text"]
    assert up.headers[0]["authorization"] == "Bearer test"


def test_full_history_keeps_tokens_stable_between_requests() -> None:
    up = Upstream()
    with client(up) as c:
        first = c.post("/openai/v1/responses", json={"model": "m", "input": EMAIL})
        history = [{"role": "user", "content": EMAIL}, *first.json()["output"], {"role": "user", "content": EMAIL}]
        second = c.post("/openai/v1/responses", json={"model": "m", "input": history})
    assert second.status_code == 200
    assert up.received[0]["input"] == up.received[1]["input"][0]["content"]
    assert EMAIL not in json.dumps(up.received)
    assert EMAIL in second.text


def test_responses_lite_first_turn_masks_nested_tools_and_message() -> None:
    up = Upstream()
    body = {
        "model": "test-model",
        "input": [
            {
                "type": "additional_tools",
                "id": "at_test",
                "role": "developer",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "functions",
                        "description": EMAIL,
                        "tools": [
                            {
                                "type": "function",
                                "name": "notify",
                                "description": EMAIL,
                                "parameters": {
                                    "type": "object",
                                    "properties": {EMAIL: {"type": "string", "default": EMAIL}},
                                },
                            }
                        ],
                    }
                ],
                "metadata": {"owner": EMAIL},
            },
            {"type": "configuration_update", "reasoning": {"effort": "high", "note": EMAIL}},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": EMAIL}]},
        ],
    }
    with client(up) as c:
        response = c.post(
            "/openai/v1/responses",
            headers={"x-openai-internal-codex-responses-lite": "true"},
            json=body,
        )
    assert response.status_code == 200
    sent = up.received[0]
    assert EMAIL not in json.dumps(sent)
    assert "[EMAIL_" in json.dumps(sent)
    assert sent["input"][0]["id"] == "at_test"
    assert sent["input"][0]["tools"][0]["tools"][0]["name"] == "notify"
    assert sent["input"][1]["reasoning"]["effort"] == "high"
    assert up.headers[0]["x-openai-internal-codex-responses-lite"] == "true"
    assert EMAIL in response.text


@pytest.mark.parametrize("value", ["false", EMAIL])
def test_responses_lite_header_never_forwards_arbitrary_text(value: str) -> None:
    up = Upstream()
    with client(up) as c:
        response = c.post(
            "/openai/v1/responses",
            headers={"x-openai-internal-codex-responses-lite": value},
            json={"input": "hello"},
        )
    assert response.status_code == 200
    assert "x-openai-internal-codex-responses-lite" not in up.headers[0]


@pytest.mark.parametrize(
    "item",
    [
        {"type": "additional_tools"},
        {"type": "additional_tools", "tools": "uninspected"},
        {"type": "additional_tools", "tools": ["uninspected"]},
        {"type": "configuration_update", "reasoning": []},
        {"type": "configuration_update", "reasoning": {"effort": 42}},
    ],
)
def test_invalid_responses_lite_items_never_reach_upstream(item: dict[str, Any]) -> None:
    up = Upstream()
    with client(up) as c:
        response = c.post("/openai/v1/responses", json={"input": [item]})
    assert response.status_code == 400
    assert not up.received


@pytest.mark.parametrize("kind", ["item_reference", "future_binary", EMAIL])
def test_unsupported_item_error_identifies_position_without_disclosing_content(kind: str) -> None:
    up = Upstream()
    with client(up) as c:
        response = c.post(
            "/openai/v1/responses",
            json={"input": [{"role": "user", "content": EMAIL}, {"type": kind, "data": EMAIL}]},
        )
    assert response.status_code == 422
    assert "input[1]" in response.json()["error"]["message"]
    assert EMAIL not in response.text
    assert ("item_reference" if kind == "item_reference" else "unknown type") in response.text
    assert not up.received


def test_compact_masks_input_and_restores_plaintext_output() -> None:
    up = Upstream()
    with client(up) as c:
        response = c.post("/openai/v1/responses/compact", json={"model": "m", "input": EMAIL})
    assert response.status_code == 200
    assert EMAIL not in json.dumps(up.received)
    assert EMAIL in response.text


@pytest.mark.parametrize(
    "extra",
    [
        {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64,AAAA"}]}]},
        {"input": [{"role": "user", "content": [{"type": "input_file", "file_id": "file-123"}]}]},
        {"input": [{"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_image"}]}]},
        {"input": [{"type": "item_reference", "id": "msg_123"}]},
        {"input": [{"role": "user", "content": [{"type": "future_binary", "data": "AAAA"}]}]},
        {"previous_response_id": "resp_123"},
        {"conversation": "conv_123"},
        {"prompt": {"id": "pmpt_123"}},
        {"background": True},
    ],
)
def test_uninspectable_responses_never_reach_upstream(extra: dict[str, Any]) -> None:
    up = Upstream()
    with client(up) as c:
        response = c.post("/openai/v1/responses", json={"model": "m", "input": "hello", **extra})
    assert response.status_code == 422
    assert not up.received


@pytest.mark.parametrize("value", [None, 42, {}, ["hello"], [{"role": "user", "content": 42}]])
def test_invalid_responses_structure_returns_400(value: Any) -> None:
    up = Upstream()
    with client(up) as c:
        response = c.post("/openai/v1/responses", json={"model": "m", "input": value})
    assert response.status_code == 400
    assert not up.received


def test_responses_stream_restores_interleaved_text_tools_and_final_snapshots() -> None:
    def stream(body: dict[str, Any]) -> list[str]:
        token = body["input"]
        events = [
            {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": token[:7]},
            {"type": "response.function_call_arguments.delta", "output_index": 1, "delta": '{"to":"' + token[:6]},
            {"type": "response.custom_tool_call_input.delta", "output_index": 2, "delta": "patch " + token[:8]},
            {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": token[7:]},
            {"type": "response.function_call_arguments.delta", "output_index": 1, "delta": token[6:] + '"}'},
            {"type": "response.custom_tool_call_input.delta", "output_index": 2, "delta": token[8:]},
            {"type": "response.output_text.done", "output_index": 0, "content_index": 0, "text": token},
            {
                "type": "response.function_call_arguments.done",
                "output_index": 1,
                "arguments": json.dumps({"to": token}),
            },
            {"type": "response.custom_tool_call_input.done", "output_index": 2, "input": "patch " + token},
            {"type": "response.content_part.done", "output_index": 0, "part": {"type": "output_text", "text": token}},
            {
                "type": "response.output_item.done",
                "output_index": 1,
                "item": {"type": "function_call", "arguments": json.dumps({"to": token})},
            },
            {
                "type": "response.completed",
                "response": {"output": [{"type": "message", "content": [{"type": "output_text", "text": token}]}]},
            },
        ]
        return [f"event: {e['type']}\ndata: {json.dumps(dict(e, sequence_number=i))}\n\n" for i, e in enumerate(events)]

    with client(Upstream(stream)) as c:
        response = c.post("/openai/v1/responses", json={"model": "m", "input": EMAIL, "stream": True})
    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    by_type = {event["type"]: event for event in events}

    def deltas(kind: str) -> str:
        return "".join(event["delta"] for event in events if event["type"] == kind)

    assert deltas("response.output_text.delta") == EMAIL
    assert json.loads(deltas("response.function_call_arguments.delta")) == {"to": EMAIL}
    assert deltas("response.custom_tool_call_input.delta") == "patch " + EMAIL
    assert by_type["response.output_text.done"]["text"] == EMAIL
    assert json.loads(by_type["response.function_call_arguments.done"]["arguments"]) == {"to": EMAIL}
    assert json.loads(by_type["response.output_item.done"]["item"]["arguments"]) == {"to": EMAIL}
    assert by_type["response.content_part.done"]["part"]["text"] == EMAIL
    assert by_type["response.completed"]["response"]["output"][0]["content"][0]["text"] == EMAIL
    assert [event["sequence_number"] for event in events] == list(range(len(events)))


def test_stream_preserves_json_escaping_and_literal_bracket_tail() -> None:
    vault = Vault()
    original = 'Example "Person"\\folder\nnext'
    token = vault.placeholder(original, "PERSON")
    transformer = StreamTransformer(vault)
    chunks: list[str] = []
    for char in json.dumps({"name": token}):
        event: dict[str, Any] = {"type": "response.function_call_arguments.delta", "output_index": 1, "delta": char}
        chunks.extend(data["delta"] for _, data in transformer.handle(event["type"], event))
    assert json.loads("".join(chunks)) == {"name": original}
    transformer.handle("", {"type": "response.output_text.delta", "output_index": 0, "delta": "list ["})
    result = transformer.handle("", {"type": "response.output_text.done", "output_index": 0, "text": "list ["})
    assert result[0][1]["delta"] == "["
    assert result[1][1]["text"] == "list ["
