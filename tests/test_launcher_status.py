"""Launcher status and resource cleanup without sockets or certificate access."""

from __future__ import annotations

import shutil
import socket
import subprocess
import threading
from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from pii_guard import launcher
from pii_guard.config import Settings
from pii_guard.detectors.base import DetectorError


@pytest.mark.parametrize("failed_warmup", [False, True])
def test_launch_reports_warmup_and_releases_resources(
    failed_warmup: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    events: list[str] = []

    @contextmanager
    def local_ollama(settings: Settings) -> Iterator[None]:
        events.append("ollama.start")
        try:
            yield
        finally:
            events.append("ollama.stop")

    class Detector:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def detect(self, text: str) -> list[object]:
            events.append("model.warmup")
            assert "Загрузка и прогрев модели" in capsys.readouterr().err
            if failed_warmup:
                raise DetectorError("Fabricated warmup failure")
            return []

        def close(self) -> None:
            events.append("model.close")

    def run(agent: str, executable: str, args: list[str], settings: Settings) -> int:
        assert not any(thread.name == "pii-startup-status" for thread in threading.enumerate())
        events.append("agent.run")
        return 7

    monkeypatch.setattr(shutil, "which", lambda _: "/fabricated/claude")
    monkeypatch.setattr(launcher, "local_ollama", local_ollama)
    monkeypatch.setattr(launcher, "LlmDetector", Detector)
    monkeypatch.setattr(launcher, "_run_with_proxy", run)
    if failed_warmup:
        with pytest.raises(launcher.LaunchError, match="не прошла проверку"):
            launcher.launch("claude", [], Settings())
    else:
        assert launcher.launch("claude", [], Settings()) == 7
    assert events == [
        "ollama.start",
        "model.warmup",
        "model.close",
        *([] if failed_warmup else ["agent.run"]),
        "ollama.stop",
    ]
    assert not any(thread.name == "pii-startup-status" for thread in threading.enumerate())
    assert ("ошибка" if failed_warmup else "готово") in capsys.readouterr().err


def test_request_status_is_enabled_only_for_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    spawned: list[dict[str, object]] = []

    class Listener:
        def __enter__(self) -> Listener:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def bind(self, address: tuple[str, int]) -> None:
            pass

        def listen(self, backlog: int) -> None:
            pass

        def getsockname(self) -> tuple[str, int]:
            return ("127.0.0.1", 12345)

        def fileno(self) -> int:
            return 123

    class Process:
        returncode = 7

        def poll(self) -> int:
            return self.returncode

    def spawn(command: list[str], **kwargs: object) -> Process:
        spawned.append(kwargs)
        return Process()

    monkeypatch.delenv("PII_GUARD_MANAGED_STATUS", raising=False)
    monkeypatch.setattr(socket, "socket", lambda *args: Listener())
    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(launcher, "_wait_proxy", lambda *args: None)
    monkeypatch.setattr(launcher, "agent_command", lambda *args: ["/fabricated/claude"])
    assert launcher._run_with_proxy("claude", "/fabricated/claude", [], Settings()) == 7
    proxy, child = spawned
    assert proxy["stderr"] is None
    proxy_env, child_env = proxy["env"], child["env"]
    assert isinstance(proxy_env, dict) and isinstance(child_env, dict)
    assert proxy_env["PII_GUARD_MANAGED_STATUS"] == "1"
    assert "PII_GUARD_MANAGED_STATUS" not in child_env
