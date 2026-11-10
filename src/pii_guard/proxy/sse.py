"""Minimal Server-Sent Events parsing and serialization."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class Event:
    """One SSE event. `data` is None for non-JSON payloads such as `[DONE]`."""

    name: str
    raw: str
    data: dict[str, Any] | None


async def events(lines: AsyncIterator[str]) -> AsyncIterator[Event]:
    name = ""
    data_lines: list[str] = []
    async for line in lines:
        if line == "":
            if data_lines or name:
                yield _build(name, data_lines)
            name, data_lines = "", []
        elif line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].removeprefix(" "))
    if data_lines or name:
        yield _build(name, data_lines)


def _build(name: str, data_lines: list[str]) -> Event:
    raw = "\n".join(data_lines)
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = None
    return Event(name, raw, parsed if isinstance(parsed, dict) else None)


def encode(name: str, data: dict[str, Any] | str) -> bytes:
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    head = f"event: {name}\n" if name else ""
    return f"{head}data: {payload}\n\n".encode()
