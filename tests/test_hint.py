"""Placeholder hint for the model and tolerant unmasking of retyped tokens."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

from pii_guard.proxy.session import PLACEHOLDER_HINT
from pii_guard.vault import Vault
from tests.test_proxy import EMAIL, Upstream, client

ANTHROPIC = (
    "/anthropic/v1/messages",
    {"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": EMAIL}]},
)
CHAT = ("/openai/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": EMAIL}]})
RESPONSES = ("/openai/v1/responses", {"model": "m", "input": EMAIL})
CLEAN = "hello there"


def post(up: Upstream, path: str, body: dict[str, Any], **settings: bool) -> None:
    with client(up, **settings) as c:
        r = c.post(path, headers={"x-api-key": "k", "authorization": "Bearer k"}, json=body)
    assert r.status_code == 200, r.text


@pytest.mark.parametrize(("path", "body"), [ANTHROPIC, CHAT, RESPONSES])
def test_hint_added_only_when_enabled_and_masked(path: str, body: dict[str, Any]) -> None:
    on, off = Upstream(), Upstream()
    post(on, path, json.loads(json.dumps(body)), proxy_hint=True)
    post(off, path, json.loads(json.dumps(body)))
    assert PLACEHOLDER_HINT in json.dumps(on.received[0])
    assert PLACEHOLDER_HINT not in json.dumps(off.received[0])


@pytest.mark.parametrize(("path", "body"), [ANTHROPIC, CHAT, RESPONSES])
def test_hint_skipped_when_nothing_was_masked(path: str, body: dict[str, Any]) -> None:
    up = Upstream()
    clean = json.loads(json.dumps(body).replace(EMAIL, CLEAN))
    post(up, path, clean, proxy_hint=True)
    assert PLACEHOLDER_HINT not in json.dumps(up.received[0])


def test_hint_appended_to_existing_system_prompt() -> None:
    up = Upstream()
    body = {**ANTHROPIC[1], "system": "Be brief."}
    post(up, ANTHROPIC[0], body, proxy_hint=True)
    assert up.received[0]["system"] == f"Be brief.\n\n{PLACEHOLDER_HINT}"
    up = Upstream()
    body = {**ANTHROPIC[1], "system": [{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}]}
    post(up, ANTHROPIC[0], body, proxy_hint=True)
    assert up.received[0]["system"][0]["text"] == "Be brief."
    assert up.received[0]["system"][-1]["text"] == PLACEHOLDER_HINT


def test_hint_does_not_leak_value() -> None:
    up = Upstream()
    post(up, *ANTHROPIC, proxy_hint=True)
    assert EMAIL not in json.dumps(up.received[0])


@pytest.mark.parametrize("mangle", [str.lower, str.upper, lambda t: t.replace("[", "[ ").replace("]", " ]")])
def test_unmask_tolerates_retyped_placeholder(mangle: Callable[[str], str]) -> None:
    vault = Vault(b"k" * 32)
    token = vault.placeholder("fake.value@example.com", "EMAIL")
    assert vault.unmask(f"see {mangle(token)} now") == "see fake.value@example.com now"


def test_unmask_leaves_unknown_tokens_alone() -> None:
    vault = Vault(b"k" * 32)
    assert vault.unmask("[PERSON_0123456789abcdef] and [PERSON_…]") == "[PERSON_0123456789abcdef] and [PERSON_…]"
