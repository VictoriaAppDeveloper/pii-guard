"""OpenAI Chat Completions adapter (also fits OpenAI-compatible APIs)."""

from __future__ import annotations

from typing import Any

from pii_guard.proxy.session import (
    PLACEHOLDER_HINT,
    InvalidRequestError,
    MaskSession,
    UnsupportedContentError,
    object_list,
    object_value,
)
from pii_guard.vault import StreamUnmasker, Vault

BINARY_PARTS = {"image_url", "input_audio", "file"}


def mask_request(body: dict[str, Any], s: MaskSession) -> dict[str, Any]:
    for message in object_list(body.get("messages", [])):
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = s.text(content)
        elif isinstance(content, list):
            for part in object_list(content):
                if not isinstance(part.get("type"), str):
                    raise InvalidRequestError("Expected a content part type")
                if part.get("type") == "text":
                    part["text"] = s.text(part.get("text", ""))
                    s.fields(part, {"type", "text"})
                elif part.get("type") in BINARY_PARTS:
                    s.binary(str(part.get("type")))
                else:
                    raise UnsupportedContentError("Unsupported Chat Completions content part")
        elif content is not None:
            s.text(content)
        for call in object_list(message.get("tool_calls") or []):
            if call.get("type") != "function":
                raise UnsupportedContentError("Unsupported Chat Completions tool call")
            function = object_value(call.get("function", {}))
            if not isinstance(function.get("arguments"), str):
                raise InvalidRequestError("Expected function arguments as a JSON string")
            function["arguments"] = s.json_string(function["arguments"])
            s.fields(function, {"name", "arguments"})
            s.fields(call, {"id", "type", "function"})
        if message.get("function_call") is not None:
            function = object_value(message["function_call"])
            if not isinstance(function.get("arguments"), str):
                raise InvalidRequestError("Expected function arguments as a JSON string")
            function["arguments"] = s.json_string(function["arguments"])
        if message.get("audio") is not None:
            s.binary("audio history")
        s.fields(message, {"role", "content", "tool_calls", "function_call", "tool_call_id", "audio"})
    s.fields(body, {"messages", "model"})
    return body


def add_hint(body: dict[str, Any]) -> None:
    messages = object_list(body.get("messages", []))
    first = messages[0] if messages else None
    if first and first.get("role") in {"system", "developer"} and isinstance(first.get("content"), str):
        first["content"] = f"{first['content']}\n\n{PLACEHOLDER_HINT}"
    else:
        body["messages"] = [{"role": "system", "content": PLACEHOLDER_HINT}, *messages]


def unmask_response(body: dict[str, Any], vault: Vault) -> dict[str, Any]:
    for choice in body.get("choices", []):
        message = choice.get("message", {})
        if isinstance(message.get("content"), str):
            message["content"] = vault.unmask(message["content"])
        for call in message.get("tool_calls") or []:
            function = call.get("function", {})
            if isinstance(function.get("arguments"), str):
                function["arguments"] = vault.unmask(function["arguments"], json_escape=True)
        function = message.get("function_call") or {}
        if isinstance(function.get("arguments"), str):
            function["arguments"] = vault.unmask(function["arguments"], json_escape=True)
    return body


class StreamTransformer:
    """Unmasks `delta.content` and tool-call argument fragments per choice."""

    def __init__(self, vault: Vault) -> None:
        self._vault = vault
        self._unmaskers: dict[tuple[int, int], StreamUnmasker] = {}  # tool index, -1 text, -2 legacy call

    def _get(self, key: tuple[int, int]) -> StreamUnmasker:
        if key not in self._unmaskers:
            self._unmaskers[key] = StreamUnmasker(self._vault, json_escape=key[1] != -1)
        return self._unmaskers[key]

    def handle(self, data: dict[str, Any]) -> dict[str, Any]:
        for choice in data.get("choices", []):
            idx = int(choice.get("index", 0))
            delta = choice.setdefault("delta", {})
            if isinstance(delta.get("content"), str):
                delta["content"] = self._get((idx, -1)).feed(delta["content"])
            for call in delta.get("tool_calls") or []:
                function = call.get("function", {})
                if isinstance(function.get("arguments"), str):
                    function["arguments"] = self._get((idx, int(call.get("index", 0)))).feed(function["arguments"])
            function = delta.get("function_call") or {}
            if isinstance(function.get("arguments"), str):
                function["arguments"] = self._get((idx, -2)).feed(function["arguments"])
            if choice.get("finish_reason"):
                self._flush(idx, delta)
        return data

    def _flush(self, idx: int, delta: dict[str, Any]) -> None:
        for key in [k for k in self._unmaskers if k[0] == idx]:
            rest = self._unmaskers.pop(key).flush()
            if not rest:
                continue
            if key[1] == -1:
                delta["content"] = (delta.get("content") or "") + rest
            elif key[1] == -2:
                function = delta.setdefault("function_call", {})
                function["arguments"] = function.get("arguments", "") + rest
            else:
                calls = delta.setdefault("tool_calls", [])
                calls.append({"index": key[1], "function": {"arguments": rest}})
