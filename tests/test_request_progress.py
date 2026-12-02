"""Slow initial context inspection and progress reporting without real services."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import httpx
import pytest
from starlette.testclient import TestClient

from pii_guard.config import Settings
from pii_guard.detectors.llm import LlmDetector
from pii_guard.engine.lists import TermLists
from pii_guard.engine.pipeline import Pipeline
from pii_guard.proxy import progress
from pii_guard.proxy.app import create_app
from pii_guard.proxy.session import MaskSession
from pii_guard.vault import Vault


def test_first_request_checks_full_context_and_followup_reuses_cache(caplog: pytest.LogCaptureFixture) -> None:
    calls: list[int] = []

    def local_model(request: httpx.Request) -> httpx.Response:
        calls.append(len(request.content))
        return httpx.Response(200, json={"message": {"content": '{"items": []}'}})

    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"content": [{"type": "text", "text": "Synthetic reply."}]})

    settings = Settings()
    detector = LlmDetector(
        "http://synthetic.invalid", "synthetic-model", 1, sensitive=True, transport=httpx.MockTransport(local_model)
    )
    pipeline = Pipeline(settings, [detector], TermLists())
    app = create_app(settings, transport=httpx.MockTransport(upstream), pipeline=pipeline)
    body: dict[str, Any] = {
        "model": "synthetic-model",
        "system": "Synthetic initial instructions. " * 350,
        "tools": [
            {
                "name": "synthetic_tool",
                "description": "Synthetic tool description. " * 120,
                "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}},
            }
        ],
        "messages": [{"role": "user", "content": "привет"}],
    }
    logger = logging.getLogger("pii_guard.proxy")
    logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger="pii_guard.proxy"), TestClient(app) as client:
            assert client.post("/anthropic/v1/messages", json=body).status_code == 200
            initial_calls = len(calls)
            body["messages"].append({"role": "user", "content": "всем подряд"})
            assert client.post("/anthropic/v1/messages", json=body).status_code == 200
        assert initial_calls > 10
        assert len(calls) - initial_calls == 2  # Only new text needs both LLM passes.
        records = [record for record in caplog.records if record.msg == "masked"]
        latest = records[-1].__dict__
        assert latest["cached_texts"] == latest["texts_checked"] - 1
        assert "привет" not in json.dumps(latest, ensure_ascii=False, default=str)
    finally:
        logger.removeHandler(caplog.handler)
        detector.close()


@pytest.mark.parametrize("fail", [False, True])
def test_progress_stops_on_success_or_failure(fail: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(progress, "PROGRESS_INTERVAL_S", 0.001)
    session = MaskSession(Pipeline(Settings(), [], TermLists()), Vault(), False, False)
    session.text("Entirely synthetic content.")

    async def scenario() -> None:
        updated = asyncio.Event()
        records: list[dict[str, Any]] = []

        class Logger:
            def info(self, message: str, *, extra: dict[str, Any]) -> None:
                records.append(extra)
                updated.set()

        monkeypatch.setattr(progress, "log", Logger())

        async def work() -> None:
            async with progress.masking_status(session, "synthetic-id", "anthropic"):
                await asyncio.wait_for(updated.wait(), timeout=2)
                if fail:
                    raise ValueError("Synthetic failure")

        if fail:
            with pytest.raises(ValueError, match="Synthetic failure"):
                await work()
        else:
            await work()
        assert not any(task.get_name() == "pii-masking-status" for task in asyncio.all_tasks())
        assert records[-1]["texts_checked"] == 1
        assert records[-1]["cached_texts"] == 0
        assert "Entirely synthetic content." not in json.dumps(records)

    asyncio.run(scenario())


def test_cancelled_request_stops_reporter() -> None:
    async def scenario() -> None:
        ready = asyncio.Event()
        session = MaskSession(Pipeline(Settings(), [], TermLists()), Vault(), False, False)

        async def work() -> None:
            async with progress.masking_status(session, "synthetic-id", "anthropic"):
                ready.set()
                await asyncio.Event().wait()

        request = asyncio.create_task(work())
        await asyncio.wait_for(ready.wait(), timeout=2)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert not any(task.get_name() == "pii-masking-status" for task in asyncio.all_tasks())

    asyncio.run(scenario())
