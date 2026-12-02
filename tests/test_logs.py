"""Managed status output exposes only allowlisted numeric fields."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator

import pytest

from pii_guard import logs


@pytest.fixture
def logger(monkeypatch: pytest.MonkeyPatch) -> Iterator[logging.Logger]:
    logger = logging.getLogger("pii_guard")
    handlers, level, propagate = logger.handlers[:], logger.level, logger.propagate
    monkeypatch.delenv("PII_GUARD_MANAGED_STATUS", raising=False)
    monkeypatch.delenv("PII_GUARD_LOG_LEVEL", raising=False)
    try:
        yield logger
    finally:
        for handler in logger.handlers:
            if handler not in handlers:
                handler.close()
        logger.handlers[:] = handlers
        logger.setLevel(level)
        logger.propagate = propagate


def test_managed_status_formats_safe_fields(
    logger: logging.Logger, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PII_GUARD_MANAGED_STATUS", "1")
    logs.setup()
    logger.info(
        "masking progress",
        extra={"elapsed_ms": 15000, "texts_checked": 12, "cached_texts": 3, "text": "fake-sensitive-content"},
    )
    logger.info(
        "masked",
        extra={"mask_ms": 12000, "texts_checked": 12, "cached_texts": 3, "text": "fake-sensitive-content"},
    )
    assert capsys.readouterr().err.splitlines() == [
        "pii-guard: Проверка контекста — 15.0 с; проверено полей: 12, из кэша: 3",
        "pii-guard: Контекст проверен за 12.0 с; полей: 12, из кэша: 3. Ожидаю ответ модели.",
    ]


def test_managed_suppresses_other_info_debug_and_short_success(
    logger: logging.Logger, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PII_GUARD_MANAGED_STATUS", "1")
    logs.setup(debug=True)
    logger.debug("masking progress", extra={"elapsed_ms": 15000})
    logger.info("unrelated fake content")
    logger.info("masked", extra={"mask_ms": 999.9})
    logger.info("masked")
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("level", [logging.WARNING, logging.ERROR])
def test_managed_preserves_warning_json(
    logger: logging.Logger, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], level: int
) -> None:
    monkeypatch.setenv("PII_GUARD_MANAGED_STATUS", "1")
    logs.setup()
    logger.log(level, "fabricated failure", extra={"operation": "mask"})
    payload = json.loads(capsys.readouterr().err)
    assert payload["level"] == logging.getLevelName(level).lower()
    assert payload["msg"] == "fabricated failure"
    assert payload["operation"] == "mask"


@pytest.mark.parametrize("value", [None, "fake-sensitive-content", True, -1, float("nan"), float("inf"), 10**400])
def test_managed_invalid_values_never_appear_in_status(
    logger: logging.Logger, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], value: object
) -> None:
    monkeypatch.setenv("PII_GUARD_MANAGED_STATUS", "1")
    logs.setup()
    logger.info("masking progress", extra={"elapsed_ms": value, "texts_checked": value, "cached_texts": value})
    logger.info("masked", extra={"mask_ms": value})
    assert capsys.readouterr().err == "pii-guard: Проверка контекста — ? с; проверено полей: ?, из кэша: ?\n"


def test_managed_missing_fields_and_threshold(
    logger: logging.Logger, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PII_GUARD_MANAGED_STATUS", "1")
    logs.setup()
    logger.info("masking progress")
    logger.info("masked", extra={"mask_ms": 1000})
    assert capsys.readouterr().err.splitlines() == [
        "pii-guard: Проверка контекста — ? с; проверено полей: ?, из кэша: ?",
        "pii-guard: Контекст проверен за 1.0 с; полей: ?, из кэша: ?. Ожидаю ответ модели.",
    ]


@pytest.mark.parametrize("managed_value", [None, "0", "true"])
def test_unmanaged_keeps_json(
    logger: logging.Logger,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    managed_value: str | None,
) -> None:
    if managed_value is not None:
        monkeypatch.setenv("PII_GUARD_MANAGED_STATUS", managed_value)
    logs.setup(debug=True)
    logger.info("masked", extra={"mask_ms": 12, "texts_checked": 2})
    logger.debug("fabricated debug")
    masked, debug = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert masked["msg"] == "masked"
    assert masked["mask_ms"] == 12
    assert masked["texts_checked"] == 2
    assert debug["level"] == "debug"
