"""Settings loaded from environment variables (prefix PII_GUARD_) and validated at startup."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlsplit

ENV_PREFIX = "PII_GUARD_"
DEFAULT_MASK_THRESHOLD = 0.7
DEFAULT_REVIEW_THRESHOLD = 0.35
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "gemma4:e2b"  # measured with `pii-guard eval`, see README
DEFAULT_NER_MODEL = "fastino/gliner2-privacy-filter-PII-multi"
DEFAULT_LLM_TIMEOUT_S = 120.0
DEFAULT_LLM_PARALLEL = 2
CLOUD_SUFFIXES = (":cloud", "-cloud")
KEEP_ALIVE_RE = re.compile(r"^(-1|\d+(ms|s|m|h)?)$")
DEFAULT_CACHE_SIZE = 2048
DEFAULT_CACHE_TTL_S = 3600.0
DEFAULT_PROXY_CONCURRENCY = 2
DEFAULT_ANTHROPIC_UPSTREAM = "https://api.anthropic.com"
DEFAULT_OPENAI_UPSTREAM = "https://api.openai.com"
DEFAULT_CHATGPT_UPSTREAM = "https://chatgpt.com/backend-api/codex"
DEFAULT_UPSTREAM_TIMEOUT_S = 600.0


class ConfigError(ValueError):
    """Raised when an environment variable has an invalid value."""


def _env(name: str, default: str) -> str:
    return os.environ.get(ENV_PREFIX + name, default).strip()


def _bool(name: str, default: bool) -> bool:
    raw = _env(name, "1" if default else "0").lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"{ENV_PREFIX}{name}: expected a boolean, got {raw!r}")


def _float(name: str, default: float, lo: float, hi: float) -> float:
    raw = _env(name, str(default))
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{ENV_PREFIX}{name}: expected a number, got {raw!r}") from exc
    if not lo <= value <= hi:
        raise ConfigError(f"{ENV_PREFIX}{name}: must be within [{lo}, {hi}], got {value}")
    return value


def _keep_alive() -> str:
    """Ollama duration ("30m", "1h", "-1" = forever); empty keeps the server default."""
    raw = _env("OLLAMA_KEEP_ALIVE", "")
    if raw and not KEEP_ALIVE_RE.match(raw):
        raise ConfigError(f"{ENV_PREFIX}OLLAMA_KEEP_ALIVE: expected e.g. 30m, 1h or -1, got {raw!r}")
    return raw


def _path(name: str) -> Path | None:
    raw = _env(name, "")
    return Path(raw).expanduser() if raw else None


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime configuration. Thresholds: score >= mask → mask, >= review → manual review."""

    mask_threshold: float = DEFAULT_MASK_THRESHOLD
    review_threshold: float = DEFAULT_REVIEW_THRESHOLD
    ner_enabled: bool = False
    ner_model: str = DEFAULT_NER_MODEL
    llm_enabled: bool = False
    llm_required: bool = True
    ollama_url: str = DEFAULT_OLLAMA_URL
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    llm_timeout_s: float = DEFAULT_LLM_TIMEOUT_S
    llm_parallel: int = DEFAULT_LLM_PARALLEL
    llm_reasons: bool = False
    ollama_keep_alive: str = ""
    llm_redact: bool = False
    llm_structured: bool = True
    llm_sensitive: bool = True
    allow_remote_llm: bool = False
    allowlist_path: Path | None = None
    denylist_path: Path | None = None
    cache_size: int = DEFAULT_CACHE_SIZE
    cache_ttl_s: float = DEFAULT_CACHE_TTL_S
    proxy_block_on_review: bool = False
    proxy_allow_binary: bool = False
    proxy_hint: bool = False
    proxy_concurrency: int = DEFAULT_PROXY_CONCURRENCY
    anthropic_upstream: str = DEFAULT_ANTHROPIC_UPSTREAM
    openai_upstream: str = DEFAULT_OPENAI_UPSTREAM
    chatgpt_upstream: str = DEFAULT_CHATGPT_UPSTREAM
    upstream_timeout_s: float = DEFAULT_UPSTREAM_TIMEOUT_S

    @property
    def llm_is_remote(self) -> bool:
        """True when text would leave the machine: a non-loopback Ollama URL or a cloud model.

        Ollama serves cloud models through the same local address, so the model name has
        to be checked too, not only the URL.
        """
        host = urlsplit(self.ollama_url).hostname or ""
        try:
            local = ip_address(host).is_loopback
        except ValueError:
            local = host.lower() == "localhost"
        name = self.ollama_model.lower()
        return not local or name.endswith(CLOUD_SUFFIXES) or name.startswith("cloud/")

    @classmethod
    def from_env(cls) -> Settings:
        mask = _float("MASK_THRESHOLD", DEFAULT_MASK_THRESHOLD, 0.0, 1.0)
        review = _float("REVIEW_THRESHOLD", DEFAULT_REVIEW_THRESHOLD, 0.0, 1.0)
        if review > mask:
            raise ConfigError("REVIEW_THRESHOLD must not exceed MASK_THRESHOLD")
        return cls(
            mask_threshold=mask,
            review_threshold=review,
            ner_enabled=_bool("NER", False),
            ner_model=_env("NER_MODEL", DEFAULT_NER_MODEL),
            llm_enabled=_bool("LLM", False),
            llm_required=_bool("LLM_REQUIRED", True),
            ollama_url=_env("OLLAMA_URL", DEFAULT_OLLAMA_URL).rstrip("/"),
            ollama_model=_env("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
            llm_timeout_s=_float("LLM_TIMEOUT_S", DEFAULT_LLM_TIMEOUT_S, 1.0, 3600.0),
            llm_parallel=int(_float("LLM_PARALLEL", DEFAULT_LLM_PARALLEL, 1, 16)),
            llm_reasons=_bool("LLM_REASONS", False),
            ollama_keep_alive=_keep_alive(),
            llm_redact=_bool("LLM_REDACT", False),
            llm_structured=_bool("LLM_STRUCTURED", True),
            llm_sensitive=_bool("LLM_SENSITIVE", True),
            allow_remote_llm=_bool("ALLOW_REMOTE_LLM", False),
            allowlist_path=_path("ALLOWLIST"),
            denylist_path=_path("DENYLIST"),
            cache_size=int(_float("CACHE_SIZE", DEFAULT_CACHE_SIZE, 0, 1_000_000)),
            cache_ttl_s=_float("CACHE_TTL_S", DEFAULT_CACHE_TTL_S, 1.0, 86_400.0),
            proxy_block_on_review=_bool("PROXY_BLOCK_ON_REVIEW", False),
            proxy_allow_binary=_bool("PROXY_ALLOW_BINARY", False),
            proxy_hint=_bool("PROXY_HINT", False),
            proxy_concurrency=int(_float("PROXY_CONCURRENCY", DEFAULT_PROXY_CONCURRENCY, 1, 64)),
            anthropic_upstream=_env("ANTHROPIC_UPSTREAM", DEFAULT_ANTHROPIC_UPSTREAM).rstrip("/"),
            openai_upstream=_env("OPENAI_UPSTREAM", DEFAULT_OPENAI_UPSTREAM).rstrip("/"),
            chatgpt_upstream=_env("CHATGPT_UPSTREAM", DEFAULT_CHATGPT_UPSTREAM).rstrip("/"),
            upstream_timeout_s=_float("UPSTREAM_TIMEOUT_S", DEFAULT_UPSTREAM_TIMEOUT_S, 1.0, 3600.0),
        )
