"""Anthropic Messages API adapter: mask requests, unmask responses and SSE streams.

Thinking blocks are never touched: they carry a signature over their exact content,
and they keep placeholders so the signature stays valid when the history is re-sent.
"""

from __future__ import annotations

from typing import Any

from pii_guard.proxy.session import MaskSession, unmask_values
from pii_guard.vault import StreamUnmasker, Vault

UNTOUCHED_BLOCKS = {"thinking", "redacted_thinking"}
# Structural fields of unknown block types that must not be rewritten.
STRUCTURAL_KEYS = {"type", "id", "tool_use_id", "name", "signature", "media_type", "cache_control", "citations"}


def mask_request(body: dict[str, Any], s: MaskSession) -> dict[str, Any]:
    system = body.get("system")
    if isinstance(system, str):
        body["system"] = s.text(system)
    elif isinstance(system, list):
        body["system"] = [_block(b, s) for b in system]
    for message in body.get("messages", []):
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = s.text(content)
        elif isinstance(content, list):
            message["content"] = [_block(b, s) for b in content]
    return body


def _block(block: Any, s: MaskSession) -> Any:
    if not isinstance(block, dict):
        return block
    kind = block.get("type")
    if kind in UNTOUCHED_BLOCKS:
        return block
    if kind == "text":
        block["text"] = s.text(str(block.get("text", "")))
    elif kind == "image":
        s.binary("image")
    elif kind == "document":
        _document(block, s)
    elif kind == "tool_use":
        block["input"] = s.values(block.get("input", {}))
    elif kind == "tool_result":
        content = block.get("content")
        if isinstance(content, str):
            block["content"] = s.text(content)
        elif isinstance(content, list):
            block["content"] = [_block(b, s) for b in content]
    else:
        for key, value in block.items():
            if key not in STRUCTURAL_KEYS:
                block[key] = s.values(value)
    return block


def _document(block: dict[str, Any], s: MaskSession) -> None:
    source = block.get("source", {})
    if source.get("type") == "text":
        source["data"] = s.text(str(source.get("data", "")))
    elif source.get("type") == "content" and isinstance(source.get("content"), list):
        source["content"] = [_block(b, s) for b in source["content"]]
    else:
        s.binary("document")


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
