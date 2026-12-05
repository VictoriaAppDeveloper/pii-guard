from __future__ import annotations

import json
import os
import signal
import socket
import ssl
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from pii_guard.cli import main
from pii_guard.config import Settings
from pii_guard.launcher import LaunchError, launch, local_ollama

EMAIL = "launch.probe@example.com"
ROOT = Path(__file__).resolve().parents[1]


class LocalServices:
    """Local Ollama and provider substitutes; never contact an external service."""

    def __init__(self) -> None:
        self.received: list[dict[str, Any]] = []
        self.paths: list[str] = []
        self.headers: list[dict[str, str]] = []
        self.metadata: dict[str, Any] = {"details": {"family": "test"}}
        self.detector_content = '{"items": []}'
        self.model_status = 200
        self.chat_calls = 0

    def handler(self) -> type[BaseHTTPRequestHandler]:
        services = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def reply(self, payload: dict[str, Any], status: int = 200) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                self.reply({"version": "test"})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/show":
                    self.reply(services.metadata, services.model_status)
                elif self.path == "/api/chat":
                    services.chat_calls += 1
                    self.reply({"message": {"content": services.detector_content}, "done": True})
                elif self.path in {"/v1/responses", "/backend-api/codex/responses"}:
                    services.received.append(body)
                    services.paths.append(self.path)
                    services.headers.append(dict(self.headers))
                    self.reply(
                        {"output": [{"type": "message", "content": [{"type": "output_text", "text": body["input"]}]}]}
                    )
                elif self.path == "/v1/messages":
                    services.received.append(body)
                    services.paths.append(self.path)
                    services.headers.append(dict(self.headers))
                    self.reply({"content": [{"type": "text", "text": body["messages"][0]["content"]}]})
                else:
                    self.reply({"error": "unexpected path"}, 404)

        return Handler


@pytest.fixture
def local_services(monkeypatch: pytest.MonkeyPatch) -> Iterator[LocalServices]:
    services = LocalServices()
    server = ThreadingHTTPServer(("127.0.0.1", 0), services.handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    for key in list(os.environ):
        if key.startswith("PII_GUARD_"):
            monkeypatch.delenv(key)
    # These fixtures own every HTTP endpoint; an inherited workstation proxy
    # must not route fake provider traffic outside the local test servers.
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(key, raising=False)
        monkeypatch.delenv(key.lower(), raising=False)
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("PII_GUARD_OLLAMA_URL", url)
    monkeypatch.setenv("PII_GUARD_OPENAI_UPSTREAM", url)
    monkeypatch.setenv("PII_GUARD_CHATGPT_UPSTREAM", url + "/backend-api/codex")
    monkeypatch.setenv("PII_GUARD_ANTHROPIC_UPSTREAM", url)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    try:
        yield services
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.fixture
def fake_agents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    report = tmp_path / "agent-report.json"
    script = textwrap.dedent("""\
        import json, os, sys, time, tomllib, urllib.request
        from pathlib import Path

        args = sys.argv[1:]
        headers = {"Content-Type": "application/json"}
        auth_mode = "api"
        is_claude = Path(sys.argv[0]).name == "claude"
        if is_claude:
            base = os.environ["ANTHROPIC_BASE_URL"]
            endpoint = base + "/v1/messages"
            body = {"messages": [{"role": "user", "content": "launch.probe@example.com"}]}
            extra = args
            proxy = base.removesuffix("/anthropic")
            if os.environ.get("ANTHROPIC_API_KEY"):
                headers["x-api-key"] = os.environ["ANTHROPIC_API_KEY"]
            else:
                auth_mode = "account"
                headers.update(Authorization="Bearer fabricated-claude-session")
                headers["anthropic-beta"] = "oauth-2025-04-20"
        else:
            config = tomllib.loads(args[1] + "\\n" + args[3])
            provider = config["model_providers"][config["model_provider"]]
            base = provider["base_url"]
            endpoint = base + "/responses"
            body = {"input": "launch.probe@example.com"}
            extra = args[4:]
            proxy = base.removesuffix("/openai/v1")
            if provider.get("requires_openai_auth"):
                auth_mode = "account"
                headers.update(Authorization="Bearer fabricated-codex-session")
                headers["ChatGPT-Account-Id"] = "fabricated-account"
            else:
                headers.update(Authorization="Bearer " + os.environ[provider["env_key"]])
        with urllib.request.urlopen(proxy + "/health", timeout=3) as response:
            health = json.load(response)
        request = urllib.request.Request(endpoint, json.dumps(body).encode(), headers)
        with urllib.request.urlopen(request, timeout=10) as response:
            reply = json.load(response)
        result = {"proxy": proxy, "cwd": os.getcwd(), "args": extra,
                  "health": health, "reply": reply, "pid": os.getpid(), "auth_mode": auth_mode}
        Path(os.environ["PII_LAUNCH_REPORT"]).write_text(json.dumps(result))
        if os.environ.get("PII_LAUNCH_WAIT"):
            time.sleep(60)
        sys.exit(int(os.environ.get("PII_LAUNCH_EXIT", "0")))
    """)
    for agent in ("claude", "codex"):
        executable = tmp_path / agent
        executable.write_text(f"#!{sys.executable}\n{script}", encoding="utf-8")
        executable.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("PII_LAUNCH_REPORT", str(report))
    monkeypatch.chdir(tmp_path)
    return report


@pytest.mark.parametrize("agent", ["claude", "codex"])
def test_managed_launch_masks_requests_preserves_cwd_and_stops_proxy(
    agent: str, fake_agents: Path, local_services: LocalServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PII_LAUNCH_EXIT", "7")
    # The launcher must not inherit relaxed proxy defaults accidentally.
    monkeypatch.setenv("PII_GUARD_LLM", "0")
    monkeypatch.setenv("PII_GUARD_LLM_REQUIRED", "0")
    assert main([agent, "--", "--model", "test-model"]) == 7
    report = json.loads(fake_agents.read_text())
    assert report["args"] == ["--model", "test-model"]
    assert report["cwd"] == str(fake_agents.parent)
    assert "llm" in report["health"]["detectors"]
    assert EMAIL not in json.dumps(local_services.received)
    assert "[EMAIL_" in json.dumps(local_services.received)
    assert EMAIL in json.dumps(report["reply"])
    with httpx.Client(trust_env=False, timeout=1, verify=ssl.create_default_context()) as client:
        with pytest.raises(httpx.ConnectError):
            client.get(report["proxy"] + "/health")
        assert client.get(os.environ["PII_GUARD_OLLAMA_URL"] + "/api/version").status_code == 200


@pytest.mark.parametrize("failure", ["cloud", "missing", "invalid_detector"])
def test_failed_preflight_does_not_launch_agent(
    failure: str, fake_agents: Path, local_services: LocalServices, capsys: pytest.CaptureFixture[str]
) -> None:
    if failure == "cloud":
        local_services.metadata = {"remote_model": "remote-test", "remote_host": "https://example.invalid"}
    elif failure == "missing":
        local_services.model_status = 404
    else:
        local_services.detector_content = "{}"
    assert main(["claude"]) == 2
    assert not fake_agents.exists()
    assert not local_services.received
    if failure == "missing":
        assert "ollama pull" in capsys.readouterr().err
    if failure == "cloud":
        assert local_services.chat_calls == 0


@pytest.mark.parametrize("agent", ["claude", "codex"])
def test_saved_login_is_used_without_api_keys(
    agent: str, fake_agents: Path, local_services: LocalServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    assert main([agent]) == 0
    report = json.loads(fake_agents.read_text())
    assert report["auth_mode"] == "account"
    assert EMAIL in json.dumps(report["reply"])
    assert EMAIL not in json.dumps(local_services.received)
    expected_path = "/v1/messages" if agent == "claude" else "/backend-api/codex/responses"
    assert local_services.paths == [expected_path]
    headers = {key.lower(): value for key, value in local_services.headers[0].items()}
    assert headers["authorization"] == f"Bearer fabricated-{agent}-session"
    if agent == "claude":
        assert headers["anthropic-beta"] == "oauth-2025-04-20"
    else:
        assert headers["chatgpt-account-id"] == "fabricated-account"


def test_remote_detector_cannot_be_enabled_for_launcher() -> None:
    with pytest.raises(LaunchError, match="локальная"):
        launch("claude", [], Settings(ollama_url="https://example.invalid", allow_remote_llm=True))


@pytest.mark.parametrize("args", [["-c", 'model_provider="other"'], ["--profile=test"], ["--oss"]])
def test_route_overrides_are_rejected(args: list[str]) -> None:
    with pytest.raises(LaunchError, match="маршрутизации"):
        launch("codex", args, Settings())


def test_sigterm_stops_agent_and_proxy(fake_agents: Path, local_services: LocalServices) -> None:
    env = {**os.environ, "PII_LAUNCH_WAIT": "1"}
    process = subprocess.Popen(  # noqa: S603 -- repository launcher and fabricated services
        [str(ROOT / "pii"), "claude"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    try:
        deadline = time.monotonic() + 15
        while not fake_agents.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert fake_agents.exists(), process.communicate(timeout=1)
        report = json.loads(fake_agents.read_text())
        process.send_signal(signal.SIGTERM)
        process.communicate(timeout=10)
        assert process.returncode == 128 + signal.SIGTERM
        with pytest.raises(ProcessLookupError):
            os.kill(report["pid"], 0)
        with (
            httpx.Client(trust_env=False, timeout=1, verify=ssl.create_default_context()) as client,
            pytest.raises(httpx.ConnectError),
        ):
            client.get(report["proxy"] + "/health")
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)


def test_autostart_ollama_is_stopped_on_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{reservation.getsockname()[1]}"
    pid_path = tmp_path / "ollama-pid"
    executable = tmp_path / "ollama"
    script = textwrap.dedent("""\
        import os
        from pathlib import Path
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from urllib.parse import urlsplit
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{}')
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.do_GET()
        address = urlsplit(os.environ['OLLAMA_HOST'])
        server = HTTPServer((address.hostname, address.port), Handler)
        Path(os.environ['PII_TEST_OLLAMA_PID']).write_text(str(os.getpid()))
        server.serve_forever()
    """)
    executable.write_text(f"#!{sys.executable}\n{script}", encoding="utf-8")
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("PII_TEST_OLLAMA_PID", str(pid_path))
    monkeypatch.setattr("pii_guard.launcher.DEFAULT_OLLAMA_URL", url)
    with local_ollama(Settings(ollama_url=url)):
        pid = int(pid_path.read_text())
        os.kill(pid, 0)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
