"""Run a CLI agent through a private, short-lived local masking proxy."""

from __future__ import annotations

import contextlib
import json
import os
import shlex
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import replace
from types import FrameType

import httpx

from pii_guard.config import DEFAULT_OLLAMA_URL, Settings
from pii_guard.detectors.base import DetectorError
from pii_guard.detectors.llm import LlmDetector
from pii_guard.progress import status

STARTUP_TIMEOUT_S = 15.0
STOP_TIMEOUT_S = 5.0
POLL_S = 0.1
PROVIDER = "pii_guard_launcher"


class LaunchError(Exception):
    """A startup failure that can be explained without a traceback or secrets."""


def _say(message: str) -> None:
    print(f"pii-guard: {message}", file=sys.stderr, flush=True)


def _stop(process: subprocess.Popen[bytes] | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=STOP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


@contextlib.contextmanager
def _shutdown_signals() -> Iterator[None]:
    def terminate(signum: int, _: FrameType | None) -> None:
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _validate_args(agent: str, args: list[str]) -> None:
    # These switches can replace the route configured by the launcher. All ordinary
    # model, prompt and permission options continue to belong to the agent itself.
    blocked = (
        {"-c", "--config", "-p", "--profile", "--oss", "--local-provider"}
        if agent == "codex"
        else {"--settings", "--bg", "--background", "--remote-control", "--remote"}
    )
    for arg in args:
        if arg == "--":
            break
        flag = arg.split("=", 1)[0]
        short_override = agent == "codex" and arg.startswith(("-c", "-p")) and not arg.startswith("--")
        if flag in blocked or short_override:
            raise LaunchError(
                "Параметры маршрутизации и фоновый запуск управляются pii-guard; убери конфликтующий флаг."
            )


def agent_command(agent: str, executable: str, args: list[str], url: str, env: dict[str, str]) -> list[str]:
    """Configure only this child, preserving the user's saved settings and cwd."""
    if agent == "claude":
        env["ANTHROPIC_BASE_URL"] = url + "/anthropic"
        env["CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"] = "1"
        for key in (
            "CLAUDE_CODE_USE_BEDROCK",
            "CLAUDE_CODE_USE_VERTEX",
            "CLAUDE_CODE_USE_FOUNDRY",
            "CLAUDE_CODE_USE_AWS",
        ):
            env.pop(key, None)
        return [executable, *args]
    auth = (
        'env_key="OPENAI_API_KEY", requires_openai_auth=false'
        if env.get("OPENAI_API_KEY", "").strip()
        else "requires_openai_auth=true"
    )
    provider = (
        '{name="pii-guard", base_url='
        + json.dumps(url + "/openai/v1")
        + ', wire_api="responses", supports_websockets=false, '
        + auth
        + "}"
    )
    return [executable, "-c", f'model_provider="{PROVIDER}"', "-c", f"model_providers.{PROVIDER}={provider}", *args]


def _ollama_running(client: httpx.Client, url: str) -> bool:
    try:
        response = client.get(url + "/api/version")
        response.raise_for_status()
        return True
    except httpx.ConnectError:
        return False
    except httpx.HTTPError as exc:
        raise LaunchError("Ollama не отвечает корректно; проверь PII_GUARD_OLLAMA_URL.") from exc


@contextlib.contextmanager
def local_ollama(settings: Settings) -> Iterator[None]:
    """Reuse an existing service; shut down only an Ollama started by this launcher."""
    process = None
    try:
        # Use the OS trust store while keeping proxy environment variables disabled.
        with httpx.Client(timeout=2.0, trust_env=False, verify=ssl.create_default_context()) as client:
            if not _ollama_running(client, settings.ollama_url):
                executable = shutil.which("ollama")
                if executable is None or settings.ollama_url != DEFAULT_OLLAMA_URL:
                    raise LaunchError("Запусти локальный Ollama командой `ollama serve` и повтори запуск.")
                env = {**os.environ, "OLLAMA_HOST": settings.ollama_url}
                process = subprocess.Popen(  # noqa: S603 -- resolved executable, no shell
                    [executable, "serve"],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                deadline = time.monotonic() + STARTUP_TIMEOUT_S
                while not _ollama_running(client, settings.ollama_url):
                    if process.poll() is not None or time.monotonic() >= deadline:
                        raise LaunchError("Не удалось запустить Ollama; попробуй `ollama serve` для диагностики.")
                    time.sleep(POLL_S)
            response = client.post(
                settings.ollama_url + "/api/show", json={"model": settings.ollama_model}, timeout=10.0
            )
            if response.status_code == 404:
                raise LaunchError(f"Модель не установлена. Выполни: ollama pull {shlex.quote(settings.ollama_model)}")
            response.raise_for_status()
            metadata = response.json()
            if not isinstance(metadata, dict):
                raise LaunchError("Ollama вернул неожиданный ответ при проверке модели.")
            if metadata.get("remote_model") or metadata.get("remote_host"):
                raise LaunchError("Выбранная модель Ollama работает в облаке. Выбери локальную модель.")
        yield
    except (httpx.HTTPError, ValueError) as exc:
        raise LaunchError("Не удалось проверить локальную модель Ollama.") from exc
    finally:
        _stop(process)


def _warm_model(settings: Settings) -> None:
    with status(f"Загрузка и прогрев модели {settings.ollama_model}"):
        detector = LlmDetector(
            settings.ollama_url,
            settings.ollama_model,
            settings.llm_timeout_s,
            keep_alive=settings.ollama_keep_alive or "30m",
            structured=settings.llm_structured,
        )
        try:
            detector.detect("Local privacy filter startup check.")
        except DetectorError as exc:
            raise LaunchError("Локальная модель не прошла проверку. Агент не запущен.") from exc
        finally:
            detector.close()


def _wait_proxy(process: subprocess.Popen[bytes], url: str) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    with httpx.Client(timeout=0.5, trust_env=False, verify=ssl.create_default_context()) as client:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                break
            try:
                response = client.get(url + "/health")
                if response.status_code == 200 and "llm" in response.json().get("detectors", []):
                    return
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(POLL_S)
    raise LaunchError("Не удалось запустить фильтр. Для диагностики: PII_GUARD_LLM=1 pii-guard serve")


def _run_with_proxy(agent: str, executable: str, args: list[str], settings: Settings) -> int:
    proxy = child = None
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(128)
        port = listener.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        env = {
            **os.environ,
            "PII_GUARD_LLM": "1",
            "PII_GUARD_LLM_REQUIRED": "1",
            "PII_GUARD_ALLOW_REMOTE_LLM": "0",
            "PII_GUARD_PROXY_ALLOW_BINARY": "0",
            "PII_GUARD_OLLAMA_KEEP_ALIVE": settings.ollama_keep_alive or "30m",
        }
        try:
            # Keep the bound socket open while handing it to uvicorn: there is no
            # free-port race, and no chance of attaching to an unrelated server.
            with status("Запуск PII-фильтра"):
                proxy = subprocess.Popen(  # noqa: S603 -- current interpreter, fixed module
                    [sys.executable, "-m", "pii_guard", "serve", "--fd", str(listener.fileno())],
                    env={**env, "PII_GUARD_MANAGED_STATUS": "1"},
                    pass_fds=(listener.fileno(),),
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=None,
                )
                _wait_proxy(proxy, url)
            command = agent_command(agent, executable, args, url, env)
            _say(f"фильтр готов; запускаю {agent} через {url}")
            child = subprocess.Popen(command, env=env)  # noqa: S603 -- chosen CLI and explicit argument list
            # Ctrl+C belongs to the interactive agent (cancel a turn, etc.). Keep
            # the proxy alive until the agent actually exits; SIGTERM still cleans up.
            previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
            try:
                while child.poll() is None:
                    if proxy.poll() is not None:
                        raise LaunchError("Фильтр остановился; агент завершён, чтобы не продолжать без защиты.")
                    time.sleep(POLL_S)
                return child.returncode if child.returncode >= 0 else 128 - child.returncode
            finally:
                signal.signal(signal.SIGINT, previous)
        finally:
            _stop(child)
            _stop(proxy)


def launch(agent: str, args: list[str], settings: Settings) -> int:
    if os.name != "posix":
        raise LaunchError("Автоматический запуск пока поддерживает Linux/macOS. Используй команду serve.")
    settings = replace(settings, llm_enabled=True, llm_required=True, allow_remote_llm=False, proxy_allow_binary=False)
    if settings.llm_is_remote:
        raise LaunchError("Для запуска агента нужна локальная модель Ollama; удалённый детектор запрещён.")
    if args[:1] == ["--"]:
        args = args[1:]
    _validate_args(agent, args)
    executable = shutil.which(agent)
    if executable is None:
        raise LaunchError(f"Команда {agent} не найдена. Установи {agent} CLI и повтори запуск.")
    # The agent owns login and token refresh. A missing API key is normal for
    # subscription users; never read or export the agent's credential store here.
    try:
        with _shutdown_signals(), contextlib.ExitStack() as services:
            with status("Проверка и запуск локального Ollama"):
                services.enter_context(local_ollama(settings))
            _warm_model(settings)
            return _run_with_proxy(agent, executable, args, settings)
    except OSError as exc:
        raise LaunchError(f"Не удалось запустить локальный процесс ({type(exc).__name__}).") from exc
