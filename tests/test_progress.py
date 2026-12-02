"""Startup activity reporting never touches stdout or outlives its operation."""

from __future__ import annotations

import io
import sys
import threading

import pytest

from pii_guard import progress


def test_status_keeps_stdout_clean(capsys: pytest.CaptureFixture[str]) -> None:
    with progress.status("Loading a local model"):
        print("command output")
    captured = capsys.readouterr()
    assert captured.out == "command output\n"
    assert "Loading a local model" in captured.err
    assert "готово" in captured.err
    assert "\r" not in captured.err
    assert "\x1b" not in captured.err


@pytest.mark.parametrize(
    "error,outcome",
    [(RuntimeError("test failure"), "ошибка"), (KeyboardInterrupt(), "прервано"), (SystemExit(2), "прервано")],
)
def test_failure_is_reported_and_reporter_stops(
    error: BaseException, outcome: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(type(error)), progress.status("Preparing"):
        raise error
    assert not any(thread.name == "pii-startup-status" for thread in threading.enumerate())
    output = capsys.readouterr().err
    assert outcome in output
    assert "готово" not in output


def test_slow_work_reports_activity_and_stops_before_returning(monkeypatch: pytest.MonkeyPatch) -> None:
    updated = threading.Event()

    class StatusStream(io.StringIO):
        def write(self, text: str) -> int:
            result = super().write(text)
            if self.getvalue().count("ожидание") >= 2:
                updated.set()
            return result

    stream = StatusStream()
    monkeypatch.setattr(sys, "stderr", stream)
    monkeypatch.setattr(progress, "LOG_INTERVAL_S", 0.001)
    with progress.status("Preparing"):
        assert updated.wait(timeout=2), "No status update during slow startup"
    assert not any(thread.name == "pii-startup-status" for thread in threading.enumerate())
    assert stream.getvalue().splitlines()[-1].startswith("pii-guard: Preparing — готово")


def test_terminal_status_finishes_the_line(monkeypatch: pytest.MonkeyPatch) -> None:
    class Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    stream = Terminal()
    monkeypatch.setattr(sys, "stderr", stream)
    with progress.status("Preparing"):
        pass
    assert "\r" in stream.getvalue()
    assert "готово" in stream.getvalue()
    assert stream.getvalue().endswith("\n")
