"""OpenAI Chat Completions adapter (also fits OpenAI-compatible APIs)."""

from __future__ import annotations

from typing import Any

from pii_guard.proxy.session import MaskSession
from pii_guard.vault import StreamUnmasker, Vault

BINARY_PARTS = {"image_url", "input_audio", "file"}


def mask_request(body: dict[str, Any], s: MaskSession) -> dict[str, Any]:
    for message in body.get("messages", []):
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = s.text(content)
        elif isinstance(content, list):
            for part in content:
                if part.get("type") == "text":
                    part["text"] = s.text(str(part.get("text", "")))
                elif part.get("type") in BINARY_PARTS:
                    s.binary(str(part.get("type")))
        for call in message.get("tool_calls") or []:
            function = call.get("function", {})
            if isinstance(function.get("arguments"), str):
                function["arguments"] = s.json_string(function["arguments"])
    return body


def unmask_response(body: dict[str, Any], vault: Vault) -> dict[str, Any]:
    for choice in body.get("choices", []):
        message = choice.get("message", {})
        if isinstance(message.get("content"), str):
            message["content"] = vault.unmask(message["content"])
        for call in message.get("tool_calls") or []:
            function = call.get("function", {})
            if isinstance(function.get("arguments"), str):
                function["arguments"] = vault.unmask(function["arguments"], json_escape=True)
    return body


class StreamTransformer:
    """Unmasks `delta.content` and tool-call argument fragments per choice."""

    def __init__(self, vault: Vault) -> None:
        self._vault = vault
        self._unmaskers: dict[tuple[int, int], StreamUnmasker] = {}  # (choice, tool call | -1)

    def _get(self, key: tuple[int, int]) -> StreamUnmasker:
        if key not in self._unmaskers:
            self._unmaskers[key] = StreamUnmasker(self._vault, json_escape=key[1] >= 0)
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
            if choice.get("finish_reason"):
                self._flush(idx, delta)
        return data

    def _flush(self, idx: int, delta: dict[str, Any]) -> None:
        for key in [k for k in self._unmaskers if k[0] == idx]:
            rest = self._unmaskers.pop(key).flush()
            if not rest:
                continue
            if key[1] < 0:
                delta["content"] = (delta.get("content") or "") + rest
            else:
                calls = delta.setdefault("tool_calls", [])
                calls.append({"index": key[1], "function": {"arguments": rest}})
