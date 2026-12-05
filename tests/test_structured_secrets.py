"""Structured user data keeps explicit privacy context and valid JSON semantics."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from pii_guard.config import Settings
from pii_guard.engine.lists import TermLists
from pii_guard.engine.pipeline import Pipeline
from pii_guard.proxy.app import create_app
from pii_guard.proxy.session import InvalidRequestError, MaskSession
from pii_guard.vault import Vault

PROVIDERS = ("anthropic", "chat", "responses")
SCHEMA_LOCATIONS = (
    ("anthropic", "tool_schema"),
    ("chat", "tool_schema"),
    ("responses", "tool_schema"),
    ("chat", "response_schema"),
    ("responses", "response_schema"),
    ("chat", "legacy_schema"),
    ("responses", "lite_schema"),
)
PATHS = {
    "anthropic": "/anthropic/v1/messages",
    "chat": "/openai/v1/chat/completions",
    "responses": "/openai/v1/responses",
}


def payload(provider: str, location: str, data: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"model": "synthetic-model"}
    if provider == "responses":
        body["input"] = "hello"
    else:
        body["messages"] = [{"role": "user", "content": "hello"}]
    if location == "lite_schema":
        body["input"] = [
            {
                "type": "additional_tools",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "synthetic",
                        "tools": [{"type": "function", "name": "inspect", "parameters": data}],
                    }
                ],
            }
        ]
    elif location == "tool_schema":
        if provider == "anthropic":
            body["tools"] = [{"name": "inspect", "input_schema": data}]
        elif provider == "chat":
            body["tools"] = [{"type": "function", "function": {"name": "inspect", "parameters": data}}]
        else:
            body["tools"] = [{"type": "function", "name": "inspect", "parameters": data}]
    elif location == "response_schema":
        if provider == "chat":
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "synthetic", "schema": data}}
        else:
            body["text"] = {"format": {"type": "json_schema", "name": "synthetic", "schema": data}}
    elif location == "legacy_schema":
        body["functions"] = [{"name": "inspect", "parameters": data}]
    elif location == "metadata":
        body["metadata"] = data
    elif provider == "anthropic":
        body["messages"] = [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "call1", "name": "inspect", "input": data}]}
        ]
    elif provider == "chat":
        function = {"name": "inspect", "arguments": json.dumps(data)}
        body["messages"] = [
            {"role": "assistant", "tool_calls": [{"type": "function", "id": "call1", "function": function}]}
        ]
        if location == "legacy":
            body["messages"] = [{"role": "assistant", "function_call": function}]
    else:
        body["input"] = [
            {"type": "function_call", "call_id": "call1", "name": "inspect", "arguments": json.dumps(data)}
        ]
    return body


def sent_data(provider: str, location: str, body: dict[str, Any]) -> Any:
    if location == "lite_schema":
        return body["input"][0]["tools"][0]["tools"][0]["parameters"]
    if location == "tool_schema":
        tool = body["tools"][0]
        if provider == "anthropic":
            return tool["input_schema"]
        return tool["function"]["parameters"] if provider == "chat" else tool["parameters"]
    if location == "response_schema":
        if provider == "chat":
            return body["response_format"]["json_schema"]["schema"]
        return body["text"]["format"]["schema"]
    if location == "legacy_schema":
        return body["functions"][0]["parameters"]
    if location == "metadata":
        return body["metadata"]
    if provider == "anthropic":
        return body["messages"][0]["content"][0]["input"]
    if provider == "chat":
        message = body["messages"][0]
        function = message["function_call"] if location == "legacy" else message["tool_calls"][0]["function"]
        return json.loads(function["arguments"])
    return json.loads(body["input"][0]["arguments"])


def exchange(provider: str, location: str, body: dict[str, Any]) -> tuple[httpx.Response, list[Any]]:
    received: list[Any] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        data = sent_data(provider, location, json.loads(request.content))
        received.append(data)
        if provider == "anthropic":
            result = {"content": [{"type": "tool_use", "id": "call2", "name": "inspect", "input": data}]}
        elif provider == "chat":
            result = {"choices": [{"message": {"function_call": {"name": "inspect", "arguments": json.dumps(data)}}}]}
        else:
            result = {"output": [{"type": "function_call", "name": "inspect", "arguments": json.dumps(data)}]}
        return httpx.Response(200, json=result)

    async def run() -> httpx.Response:
        settings = Settings(cache_size=0)
        app = create_app(settings, httpx.MockTransport(upstream), Pipeline(settings, lists=TermLists()))
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local.test") as client,
        ):
            return await client.post(PATHS[provider], json=body)

    return asyncio.run(run()), received


def restored_data(provider: str, response: httpx.Response) -> Any:
    body = response.json()
    if provider == "anthropic":
        return body["content"][0]["input"]
    if provider == "chat":
        return json.loads(body["choices"][0]["message"]["function_call"]["arguments"])
    return json.loads(body["output"][0]["arguments"])


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("location", ["metadata", "arguments"])
def test_explicit_context_and_exact_roundtrip(provider: str, location: str) -> None:
    data = {
        "password": [' Fictional#Suffix\\"\n ", "injected": true ', {"part": "Synthetic&Suffix"}, True, None, False],
        "diagnosis": "Synthetic syndrome",
        "nested": [{"OTP": "654321"}, {"passport": "ZZ7654321"}],
        "ordinary": {"id": 123456789, "counter": 654321, "ratio": 1.25, "active": True, "missing": None},
    }
    response, received = exchange(provider, location, payload(provider, location, data))
    assert response.status_code == 200
    sent = received[0]
    assert sent["password"][0].startswith("[SECRET_")
    assert sent["password"][1]["part"].startswith("[SECRET_")
    assert sent["password"][2:] == [True, None, False]
    assert sent["diagnosis"].startswith("[OTHER_")
    assert sent["nested"][0]["OTP"].startswith("[SECRET_")
    assert sent["nested"][1]["passport"].startswith("[GOV_ID_")
    assert sent["ordinary"] == data["ordinary"]
    assert restored_data(provider, response) == data


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("location", ["metadata", "arguments"])
@pytest.mark.parametrize("data", [{"OTP": 654321}, {"password": [{"part": 123.5}]}])
def test_sensitive_numbers_fail_closed(provider: str, location: str, data: Any) -> None:
    response, received = exchange(provider, location, payload(provider, location, data))
    assert response.status_code == 422
    assert "654321" not in response.text and "123.5" not in response.text
    assert not received


def test_legacy_chat_arguments_retain_field_context() -> None:
    data = {"password": "Fictional#Suffix", "ordinary": 654321}
    response, received = exchange("chat", "legacy", payload("chat", "legacy", data))
    assert response.status_code == 200
    assert received[0]["password"].startswith("[SECRET_")
    assert received[0]["ordinary"] == 654321
    assert restored_data("chat", response) == data


@pytest.mark.parametrize(("provider", "location"), SCHEMA_LOCATIONS)
def test_schema_identifiers_and_enum_references_remain_consistent(provider: str, location: str) -> None:
    schema = {
        "type": "object",
        "properties": {
            "password": {
                "type": "string",
                "description": "A synthetic credential",
                "default": "Fictional#Suffix",
                "enum": ["Fictional#Suffix"],
            },
            "state": {"type": "string", "enum": ["ready", "waiting"]},
        },
        "required": ["password", "state"],
        "additionalProperties": False,
    }
    body = payload(provider, location, schema)
    response, received = exchange(provider, location, body)
    assert response.status_code == 200
    sent = received[0]
    assert sent["properties"]["password"]["type"] == "string"
    assert sent["properties"]["password"]["description"] == "A synthetic credential"
    assert sent["properties"]["password"]["default"].startswith("[SECRET_")
    assert sent["properties"]["password"]["enum"] == [sent["properties"]["password"]["default"]]
    assert sent["required"] == schema["required"]
    assert sent["properties"]["state"]["enum"] == ["ready", "waiting"]
    assert restored_data(provider, response) == schema


@pytest.mark.parametrize("provider", PROVIDERS)
def test_schema_named_user_data_is_still_inspected(provider: str) -> None:
    data = {"schema": {"password": "Fictional#Suffix"}}
    response, received = exchange(provider, "metadata", payload(provider, "metadata", data))
    assert response.status_code == 200
    assert received[0]["schema"]["password"].startswith("[SECRET_")
    assert restored_data(provider, response) == data


def test_non_string_object_keys_fail_safely() -> None:
    session = MaskSession(Pipeline(Settings()), Vault(), False, False)
    with pytest.raises(InvalidRequestError, match="string object keys"):
        session.values({123: "synthetic"})


@pytest.mark.parametrize("provider", PROVIDERS)
def test_malformed_schema_map_is_not_forwarded(provider: str) -> None:
    response, received = exchange(provider, "tool_schema", payload(provider, "tool_schema", {"properties": [None]}))
    assert response.status_code == 400
    assert not received


@pytest.mark.parametrize("provider", ["chat", "responses"])
def test_malformed_arguments_are_rejected_without_data_in_errors(provider: str) -> None:
    body = payload(provider, "arguments", {})
    malformed = '{"password": "Fictional#Suffix",'
    if provider == "chat":
        body["messages"][0]["tool_calls"][0]["function"]["arguments"] = malformed
    else:
        body["input"][0]["arguments"] = malformed
    response, received = exchange(provider, "arguments", body)
    assert response.status_code == 400
    assert "Fictional" not in response.text
    assert not received


@pytest.mark.parametrize(("provider", "location"), SCHEMA_LOCATIONS)
def test_schema_dependent_required_names_stay_consistent(provider: str, location: str) -> None:
    schema = {
        "type": "object",
        "properties": {"password": {"type": "string"}, "username": {"type": "string"}},
        "dependentRequired": {"password": ["username"], "username": ["password"]},
    }
    response, received = exchange(provider, location, payload(provider, location, schema))
    assert response.status_code == 200
    assert received[0] == schema
    assert restored_data(provider, response) == schema


@pytest.mark.parametrize(("provider", "location"), SCHEMA_LOCATIONS)
def test_legacy_dependencies_preserve_names_and_inspect_nested_schemas(provider: str, location: str) -> None:
    schema = {
        "type": "object",
        "properties": {"password": {"type": "string"}, "username": {"type": "string"}},
        "dependencies": {
            "password": ["username"],
            "username": {"properties": {"password": {"type": "string", "default": "Fictional#Suffix"}}},
        },
    }
    response, received = exchange(provider, location, payload(provider, location, schema))
    assert response.status_code == 200
    assert received[0]["dependencies"]["password"] == ["username"]
    assert received[0]["dependencies"]["username"]["properties"]["password"]["default"].startswith("[SECRET_")
    assert restored_data(provider, response) == schema


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("reference", ["$ref", "$dynamicRef", "$recursiveRef"])
def test_sensitive_referenced_schema_fails_closed(provider: str, reference: str) -> None:
    schema = {
        "type": "object",
        "properties": {"password": {reference: "#/$defs/credential"}},
        "$defs": {
            "credential": {
                "type": "string",
                "enum": ["Fictional#Suffix"],
                "default": "Fictional#Suffix",
                "examples": ["Fictional#Suffix"],
            }
        },
    }
    response, received = exchange(provider, "tool_schema", payload(provider, "tool_schema", schema))
    assert response.status_code == 422
    assert "Fictional" not in response.text
    assert not received


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("location", ["metadata", "arguments"])
@pytest.mark.parametrize("wrapper", ["schema", "input_schema", "parameters"])
def test_schema_shaped_user_data_keeps_sensitive_scalar_context(provider: str, location: str, wrapper: str) -> None:
    data = {wrapper: {"properties": {"password": {"type": "Fictional#Suffix", "required": ["SyntheticRequired"]}}}}
    response, received = exchange(provider, location, payload(provider, location, data))
    assert response.status_code == 200
    sent = received[0][wrapper]["properties"]["password"]
    assert sent["type"].startswith("[SECRET_")
    assert sent["required"][0].startswith("[SECRET_")
    assert restored_data(provider, response) == data


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("location", ["metadata", "arguments"])
@pytest.mark.parametrize("wrapper", ["schema", "input_schema", "parameters"])
def test_schema_shaped_user_data_cannot_forward_sensitive_numbers(provider: str, location: str, wrapper: str) -> None:
    data = {wrapper: {"properties": {"password": {"type": "Fictional#Suffix"}, "OTP": {"type": 654321}}}}
    response, received = exchange(provider, location, payload(provider, location, data))
    assert response.status_code == 422
    assert "Fictional" not in response.text and "654321" not in response.text
    assert not received


@pytest.mark.parametrize("provider", PROVIDERS)
def test_boolean_schema_leaves_stay_boolean(provider: str) -> None:
    data = {"schema": {"properties": {"password": False, "username": True}}}
    response, received = exchange(provider, "metadata", payload(provider, "metadata", data))
    assert response.status_code == 200
    assert received[0] == data
