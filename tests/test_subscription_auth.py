from __future__ import annotations

import json

import pytest

from tests.test_proxy import EMAIL, Upstream, client


def test_claude_oauth_headers_are_forwarded_while_content_is_masked() -> None:
    up = Upstream()
    headers = {
        "authorization": "Bearer fabricated-claude-token",
        "anthropic-beta": "oauth-2025-04-20,interleaved-thinking-2025-05-14",
        "cookie": "must-not-be-forwarded",
    }
    with client(up) as c:
        response = c.post(
            "/anthropic/v1/messages", headers=headers, json={"messages": [{"role": "user", "content": EMAIL}]}
        )
    assert response.status_code == 200
    assert up.urls[0].host == "api.anthropic.com"
    assert up.headers[0]["authorization"] == headers["authorization"]
    assert up.headers[0]["anthropic-beta"] == headers["anthropic-beta"]
    assert "x-api-key" not in up.headers[0]
    assert "cookie" not in up.headers[0]
    assert EMAIL not in json.dumps(up.received)


@pytest.mark.parametrize("endpoint", ["responses", "responses/compact"])
def test_codex_subscription_uses_chatgpt_backend(endpoint: str) -> None:
    up = Upstream()
    headers = {
        "authorization": "Bearer fabricated-codex-token",
        "ChatGPT-Account-Id": "fabricated-account",
        "originator": "codex_cli_rs",
        "openai-beta": "responses=experimental",
        "x-codex-turn-state": "fabricated-turn-state",
        "x-openai-internal-codex-responses-lite": "true",
        "x-codex-turn-metadata": EMAIL,
    }
    with client(up) as c:
        response = c.post("/openai/v1/" + endpoint, headers=headers, json={"model": "m", "input": EMAIL})
    assert response.status_code == 200
    assert str(up.urls[0]) == "https://chatgpt.com/backend-api/codex/" + endpoint
    assert up.headers[0]["chatgpt-account-id"] == "fabricated-account"
    assert up.headers[0]["authorization"] == headers["authorization"]
    assert up.headers[0]["originator"] == "codex_cli_rs"
    assert up.headers[0]["x-codex-turn-state"] == "fabricated-turn-state"
    assert up.headers[0]["x-openai-internal-codex-responses-lite"] == "true"
    assert "x-codex-turn-metadata" not in up.headers[0]
    assert EMAIL not in json.dumps(up.received)


def test_api_key_request_still_uses_public_api() -> None:
    up = Upstream()
    with client(up) as c:
        response = c.post(
            "/openai/v1/responses", headers={"authorization": "Bearer test-key"}, json={"model": "m", "input": EMAIL}
        )
    assert response.status_code == 200
    assert str(up.urls[0]) == "https://api.openai.com/v1/responses"


def test_chatgpt_account_does_not_fall_back_to_chat_completions() -> None:
    up = Upstream()
    with client(up) as c:
        response = c.post(
            "/openai/v1/chat/completions",
            headers={"chatgpt-account-id": "fabricated-account"},
            json={"messages": [{"role": "user", "content": EMAIL}]},
        )
    assert response.status_code == 422
    assert not up.received
