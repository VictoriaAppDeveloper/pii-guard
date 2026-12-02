"""Anthropic Messages API adapter: mask requests, unmask responses and SSE streams.

Thinking blocks are never touched: they carry a signature over their exact content,
and they keep placeholders so the signature stays valid when the history is re-sent.
"""

from __future__ import annotations

from typing import Any

from pii_guard.proxy.session import (
    PLACEHOLDER_HINT,
    InvalidRequestError,
    MaskSession,
    UnsupportedContentError,
    object_list,
    object_value,
    unmask_values,
)
from pii_guard.vault import StreamUnmasker, Vault


def mask_request(body: dict[str, Any], s: MaskSession) -> dict[str, Any]:
    system = body.get("system")
    if isinstance(system, str):
        body["system"] = s.text(system)
    elif isinstance(system, list):
        body["system"] = [_block(b, s) for b in system]
    elif system is not None:
        s.text(system)
    for message in object_list(body.get("messages", [])):
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = s.text(content)
        elif isinstance(content, list):
            message["content"] = [_block(b, s) for b in content]
        else:
            s.text(content)
        s.fields(message, {"role", "content"})
    s.fields(body, {"system", "messages", "model"})
    return body


def add_hint(body: dict[str, Any]) -> None:
    system = body.get("system")
    if isinstance(system, str) and system:
        body["system"] = f"{system}\n\n{PLACEHOLDER_HINT}"
    elif isinstance(system, list):
        body["system"] = [*system, {"type": "text", "text": PLACEHOLDER_HINT}]
    else:
        body["system"] = PLACEHOLDER_HINT


def _block(block: Any, s: MaskSession) -> Any:
    block = object_value(block)
    kind = block.get("type")
    if not isinstance(kind, str):
        raise InvalidRequestError("Expected a content block type")
    if kind == "thinking":
        s.signed_text(block.get("thinking", ""))
        return block
    if kind == "redacted_thinking":
        return block
    if kind == "text":
        block["text"] = s.text(block.get("text", ""))
        s.fields(block, {"type", "text", "cache_control"})
    elif kind == "image":
        s.binary("image")
    elif kind == "document":
        _document(block, s)
    elif kind == "tool_use":
        block["input"] = s.values(block.get("input", {}))
        s.fields(block, {"type", "id", "name", "input", "cache_control"})
    elif kind == "tool_result":
        content = block.get("content")
        if isinstance(content, str):
            block["content"] = s.text(content)
        elif isinstance(content, list):
            block["content"] = [_block(b, s) for b in content]
        elif content is not None:
            s.text(content)
        s.fields(block, {"type", "tool_use_id", "content", "cache_control"})
    else:
        raise UnsupportedContentError("Unsupported Anthropic content block")
    return block


def _document(block: dict[str, Any], s: MaskSession) -> None:
    source = object_value(block.get("source", {}))
    if source.get("type") == "text":
        source["data"] = s.text(source.get("data", ""))
    elif source.get("type") == "content" and isinstance(source.get("content"), list):
        source["content"] = [_block(b, s) for b in source["content"]]
    else:
        s.binary("document")
    s.fields(block, {"type", "source", "cache_control"})


def unmask_response(body: dict[str, Any], vault: Vault) -> dict[str, Any]:
    for block in body.get("content", []):
        if block.get("type") == "text":
            block["text"] = vault.unmask(block.get("text", ""))
        elif block.get("type") == "tool_use":
            block["input"] = unmask_values(block.get("input", {}), vault)
    return body


class StreamTransformer:
    """Rewrites SSE events; one unmasker per content block index."""

    def __init__(self, vault: Vault) -> None:
        self._vault = vault
        self._blocks: dict[int, tuple[StreamUnmasker, str]] = {}

    def handle(self, event: str, data: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        kind = data.get("type")
        index = data.get("index", 0)
        if kind == "content_block_start":
            block = data.get("content_block", {})
            if block.get("type") == "text":
                self._blocks[index] = (StreamUnmasker(self._vault), "text_delta")
                block["text"] = self._vault.unmask(block.get("text", ""))
            elif block.get("type") == "tool_use":
                self._blocks[index] = (StreamUnmasker(self._vault, json_escape=True), "input_json_delta")
                block["input"] = unmask_values(block.get("input", {}), self._vault)
        elif kind == "content_block_delta" and index in self._blocks:
            unmasker, _ = self._blocks[index]
            delta = data.get("delta", {})
            if delta.get("type") == "text_delta":
                delta["text"] = unmasker.feed(delta.get("text", ""))
            elif delta.get("type") == "input_json_delta":
                delta["partial_json"] = unmasker.feed(delta.get("partial_json", ""))
        elif kind == "content_block_stop" and index in self._blocks:
            unmasker, delta_type = self._blocks.pop(index)
            rest = unmasker.flush()
            if rest:
                field = "text" if delta_type == "text_delta" else "partial_json"
                tail = {"type": "content_block_delta", "index": index, "delta": {"type": delta_type, field: rest}}
                return [("content_block_delta", tail), (event, data)]
        return [(event, data)]
