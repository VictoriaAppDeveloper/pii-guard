"""OpenAI Responses API adapter, including Codex function and custom tools."""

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

ITEM_FIELDS = {"type", "id", "call_id", "name", "role", "status"}
BINARY_PARTS = {"input_image", "input_file", "input_audio"}
# Only report known protocol names: arbitrary type strings may themselves contain PII.
UNSUPPORTED_ITEM_TYPES = {
    "agent_message",
    "local_shell_call",
    "tool_search_call",
    "tool_search_output",
    "web_search_call",
    "image_generation_call",
    "mcp_tool_call_output",
    "item_reference",
    "compaction_trigger",
    "context_compaction",
}
DELTA_FIELDS = {
    "response.output_text": "text",
    "response.refusal": "refusal",
    "response.function_call_arguments": "arguments",
    "response.custom_tool_call_input": "input",
    "response.reasoning_summary_text": "text",
    "response.reasoning_text": "text",
}


def mask_request(body: dict[str, Any], s: MaskSession) -> dict[str, Any]:
    # A request-local vault needs the full plaintext history to restore old tokens.
    if any(body.get(key) for key in ("previous_response_id", "conversation", "prompt")):
        raise UnsupportedContentError(
            "Send the full input history; remote history and stored prompts are not supported"
        )
    if body.get("background"):
        raise UnsupportedContentError("Background responses are not supported")
    if "instructions" in body and body["instructions"] is not None:
        body["instructions"] = s.text(body["instructions"])
    value = body.get("input")
    if isinstance(value, str):
        body["input"] = s.text(value)
    else:
        for index, item in enumerate(object_list(value)):
            _item(item, s, index)
    s.fields(body, {"input", "instructions", "model", "include"})
    return body


def add_hint(body: dict[str, Any]) -> None:
    instructions = body.get("instructions")
    body["instructions"] = (
        f"{instructions}\n\n{PLACEHOLDER_HINT}" if isinstance(instructions, str) and instructions else PLACEHOLDER_HINT
    )


def _content(value: Any, s: MaskSession) -> Any:
    if isinstance(value, str):
        return s.text(value)
    for part in object_list(value):
        kind = part.get("type")
        if not isinstance(kind, str):
            raise InvalidRequestError("Expected a content part type")
        if kind in BINARY_PARTS:
            s.binary("Responses attachment")
        elif kind in {"input_text", "output_text", "summary_text", "reasoning_text", "text"}:
            part["text"] = s.text(part.get("text"))
            s.fields(part, {"type", "text"})
        elif kind == "refusal":
            part["refusal"] = s.text(part.get("refusal"))
            s.fields(part, {"type", "refusal"})
        else:
            raise UnsupportedContentError("Unsupported Responses content part")
    return value


def _item(item: dict[str, Any], s: MaskSession, index: int) -> None:
    kind = item.get("type", "message")
    if not isinstance(kind, str):
        raise InvalidRequestError("Expected an input item type")
    handled = set(ITEM_FIELDS)
    if kind == "message":
        item["content"] = _content(item.get("content"), s)
        handled.add("content")
    elif kind == "additional_tools":
        # Responses Lite moves tool declarations into input history. Inspect names,
        # descriptions, nested namespaces and schemas just like top-level tools.
        item["tools"] = s.specifications(object_list(item.get("tools")))
        handled.add("tools")
    elif kind == "configuration_update":
        reasoning = object_value(item.get("reasoning"))
        reasoning["effort"] = s.text(reasoning.get("effort"))
        s.fields(reasoning, {"effort"})
        handled.add("reasoning")
    elif kind == "function_call":
        if not isinstance(item.get("arguments"), str):
            raise InvalidRequestError("Expected function arguments as a JSON string")
        item["arguments"] = s.json_string(item["arguments"])
        handled.add("arguments")
    elif kind == "custom_tool_call":
        item["input"] = s.text(item.get("input"))
        handled.add("input")
    elif kind in {"function_call_output", "custom_tool_call_output"}:
        item["output"] = _content(item.get("output"), s)
        handled.add("output")
    elif kind == "reasoning":
        # Provider-generated encrypted state must remain byte-for-byte intact.
        for key in ("summary", "content"):
            if key in item:
                item[key] = _content(item[key], s)
        handled.update({"summary", "content", "encrypted_content"})
    elif kind == "compaction":
        handled.add("encrypted_content")  # encrypted provider-generated conversation state
    else:
        label = kind if kind in UNSUPPORTED_ITEM_TYPES else "unknown type"
        raise UnsupportedContentError(f"Unsupported Responses input item at input[{index}]: {label}")
    s.fields(item, handled)


def _unmask_item(item: dict[str, Any], vault: Vault) -> None:
    for key in ("content", "summary", "input", "output"):
        if key in item:
            item[key] = unmask_values(item[key], vault)
    if isinstance(item.get("arguments"), str):
        item["arguments"] = vault.unmask(item["arguments"], json_escape=True)


def unmask_response(body: dict[str, Any], vault: Vault) -> dict[str, Any]:
    for item in body.get("output", []):
        _unmask_item(item, vault)
    return body


class StreamTransformer:
    """Restore deltas and their complete copies without mixing parallel output items."""

    def __init__(self, vault: Vault) -> None:
        self._vault = vault
        self._streams: dict[tuple[str, int, int], tuple[StreamUnmasker, dict[str, Any]]] = {}
        self._sequence: int | None = None

    @staticmethod
    def _key(prefix: str, data: dict[str, Any]) -> tuple[str, int, int]:
        return prefix, data.get("output_index", 0), data.get("content_index", data.get("summary_index", 0))

    def handle(self, event: str, data: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        kind = data.get("type", event)
        prefix, _, suffix = kind.rpartition(".")
        result: list[tuple[str, dict[str, Any]]] = []
        if prefix in DELTA_FIELDS and suffix == "delta":
            key = self._key(prefix, data)
            if key not in self._streams:
                self._streams[key] = (StreamUnmasker(self._vault, json_escape=prefix.endswith("arguments")), {})
            unmasker, _ = self._streams[key]
            self._streams[key] = unmasker, data.copy()
            data["delta"] = unmasker.feed(data.get("delta", ""))
        elif prefix in DELTA_FIELDS and suffix == "done":
            result.extend(self._flush([self._key(prefix, data)]))
            field = DELTA_FIELDS[prefix]
            if isinstance(data.get(field), str):
                data[field] = self._vault.unmask(data[field], json_escape=field == "arguments")
        elif kind in {"response.output_item.added", "response.output_item.done"}:
            if suffix == "done":
                result.extend(self._flush([key for key in self._streams if key[1] == data.get("output_index", 0)]))
            _unmask_item(data.get("item", {}), self._vault)
        elif kind in {
            "response.content_part.added",
            "response.content_part.done",
            "response.reasoning_summary_part.done",
        }:
            data["part"] = unmask_values(data.get("part", {}), self._vault)
        elif isinstance(data.get("response"), dict):
            if kind in {"response.completed", "response.incomplete", "response.failed"}:
                result.extend(self._flush(list(self._streams)))
            unmask_response(data["response"], self._vault)
        result.append((event, data))
        # Flushing an unfinished literal '[' can insert a delta; keep event ordering valid.
        if "sequence_number" in data and self._sequence is None:
            self._sequence = data["sequence_number"]
        for _, payload in result:
            if self._sequence is not None:
                payload["sequence_number"] = self._sequence
                self._sequence += 1
        return result

    def _flush(self, keys: list[tuple[str, int, int]]) -> list[tuple[str, dict[str, Any]]]:
        result = []
        for key in keys:
            stream = self._streams.pop(key, None)
            if stream is not None:
                unmasker, template = stream
                rest = unmasker.flush()
                if rest:
                    result.append((key[0] + ".delta", {**template, "delta": rest}))
        return result
