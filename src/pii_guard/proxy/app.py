"""Local masking proxy. Point SDKs at it via base URL:

Anthropic: http://127.0.0.1:8787/anthropic   OpenAI: http://127.0.0.1:8787/openai/v1
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import anyio
import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from pii_guard.config import ConfigError, Settings
from pii_guard.detectors.base import DetectorError
from pii_guard.engine.cache import LruTtlCache
from pii_guard.engine.pipeline import Pipeline
from pii_guard.proxy import anthropic, openai, responses
from pii_guard.proxy.errors import error_response
from pii_guard.proxy.progress import masking_status
from pii_guard.proxy.session import (
    BinaryContentError,
    InvalidRequestError,
    MaskSession,
    ReviewRequiredError,
    UnsupportedContentError,
)
from pii_guard.proxy.sse import encode, events
from pii_guard.vault import Vault

log = logging.getLogger("pii_guard.proxy")

MAX_BODY_BYTES = 32 * 1024 * 1024
LABEL_MEMORY_SIZE = 50_000
LABEL_MEMORY_TTL_S = 24 * 3600.0
REQUEST_HEADERS = {
    "x-api-key",
    "authorization",
    "anthropic-version",
    "anthropic-beta",
    "content-type",
    "accept",
    "openai-organization",
    "openai-project",
}
CODEX_HEADERS = {"chatgpt-account-id", "openai-beta", "originator", "version", "x-codex-turn-state"}
RESPONSES_LITE_HEADER = "x-openai-internal-codex-responses-lite"
RESPONSE_HEADER_PREFIXES = (
    "content-type",
    "request-id",
    "x-request-id",
    "retry-after",
    "anthropic-ratelimit-",
    "x-ratelimit-",
    "x-codex-turn-state",
)


def create_app(
    settings: Settings, transport: httpx.AsyncBaseTransport | None = None, pipeline: Pipeline | None = None
) -> Starlette:
    if settings.llm_enabled and settings.llm_is_remote and not settings.allow_remote_llm:
        raise ConfigError("The proxy requires a local LLM; unmasked text must not be sent to a remote detector")
    pipe = pipeline or Pipeline(settings)
    secret = Vault().secret  # one per process: placeholders stay stable across requests
    labels: LruTtlCache[str] = LruTtlCache(LABEL_MEMORY_SIZE, LABEL_MEMORY_TTL_S)
    limiter = anyio.CapacityLimiter(settings.proxy_concurrency)
    client = httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(settings.upstream_timeout_s, connect=10.0))

    async def proxy(request: Request, provider: str, upstream: str, upstream_path: str | None = None) -> Response:
        rid = uuid.uuid4().hex[:12]
        started = time.monotonic()
        try:
            length = int(request.headers.get("content-length") or 0)
            if length < 0:
                raise ValueError
        except ValueError:
            return error_response(provider, 400, "invalid_request", "Invalid Content-Length")
        if length > MAX_BODY_BYTES:
            return error_response(provider, 413, "request_too_large", "Request body too large")
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > MAX_BODY_BYTES:
                return error_response(provider, 413, "request_too_large", "Request body too large")
            raw.extend(chunk)
        try:
            body: dict[str, Any] = json.loads(raw)
        except (ValueError, RecursionError):
            return error_response(provider, 400, "invalid_json", "Request body is not valid JSON")
        if not isinstance(body, dict) or not body:
            return error_response(provider, 400, "invalid_request", "Expected a non-empty JSON object")
        vault = Vault(secret, labels)
        session = MaskSession(pipe, vault, settings.proxy_block_on_review, settings.proxy_allow_binary)
        adapter = anthropic if provider == "anthropic" else responses if "/responses" in request.url.path else openai
        mask_started = time.monotonic()
        try:
            async with masking_status(session, rid, provider):
                await anyio.to_thread.run_sync(lambda: adapter.mask_request(body, session), limiter=limiter)
                session.finish()
                if settings.proxy_hint and session.labels:
                    adapter.add_hint(body)
        except ReviewRequiredError as exc:
            log.info("blocked: review required", extra={"rid": rid, "items": len(exc.items)})
            return error_response(provider, 422, "pii_review_required", str(exc), {"items": exc.describe()})
        except BinaryContentError as exc:
            log.info("blocked: binary content", extra={"rid": rid})
            return error_response(provider, 422, "pii_binary_content", str(exc))
        except UnsupportedContentError as exc:
            return error_response(provider, 422, "pii_unsupported_content", str(exc))
        except (InvalidRequestError, RecursionError):
            return error_response(provider, 400, "invalid_request", "Invalid request structure")
        except DetectorError as exc:
            log.error("detector failed", extra={"rid": rid, "error": type(exc).__name__})
            return error_response(
                provider, 503, "pii_detector_unavailable", "PII detector unavailable; request not sent"
            )
        log.info(
            "masked",
            extra={
                "rid": rid,
                "provider": provider,
                "labels": dict(session.labels),
                "degraded": sorted(session.degraded),
                "mask_ms": int((time.monotonic() - mask_started) * 1000),
                **session.stats,
            },
        )
        allowed_headers = REQUEST_HEADERS
        if provider == "openai" and request.headers.get("chatgpt-account-id"):
            allowed_headers = allowed_headers | CODEX_HEADERS
        headers = {k: v for k, v in request.headers.items() if k.lower() in allowed_headers}
        if provider == "openai" and request.headers.get(RESPONSES_LITE_HEADER) == "true":
            # This boolean selects the wire format; never relay arbitrary header text.
            headers[RESPONSES_LITE_HEADER] = "true"
        url = upstream + (upstream_path or request.url.path.split(f"/{provider}", 1)[1])
        upstream_req = client.build_request("POST", url, headers=headers, json=body)
        try:
            response = await client.send(upstream_req, stream=True)
        except httpx.HTTPError as exc:
            log.error("upstream unreachable", extra={"rid": rid, "url": url, "error": type(exc).__name__})
            return error_response(provider, 502, "upstream_unreachable", f"Upstream error: {type(exc).__name__}")
        out_headers = {k: v for k, v in response.headers.items() if k.lower().startswith(RESPONSE_HEADER_PREFIXES)}
        out_headers["x-pii-guard-request-id"] = rid
        log.info(
            "upstream",
            extra={
                "rid": rid,
                "status": response.status_code,
                "url": url,
                "duration_ms": int((time.monotonic() - started) * 1000),
            },
        )
        if body.get("stream") and response.status_code == 200:
            stream_provider = "responses" if adapter is responses else provider
            return StreamingResponse(_stream(response, stream_provider, vault), status_code=200, headers=out_headers)
        try:
            content = await response.aread()
        finally:
            await response.aclose()
        if response.status_code == 200:
            try:
                payload = json.loads(content)
                if not isinstance(payload, dict):
                    raise ValueError
                content = json.dumps(adapter.unmask_response(payload, vault), ensure_ascii=False).encode()
            except (ValueError, TypeError, AttributeError):
                return error_response(
                    provider, 502, "invalid_upstream_response", "Upstream returned an invalid response"
                )
            out_headers["content-type"] = "application/json"
        return Response(content, status_code=response.status_code, headers=out_headers)

    async def anthropic_route(request: Request) -> Response:
        return await proxy(request, "anthropic", settings.anthropic_upstream)

    async def openai_route(request: Request) -> Response:
        if request.headers.get("chatgpt-account-id"):
            path = request.url.path.removeprefix("/openai/v1")
            if path not in {"/responses", "/responses/compact"}:
                return error_response("openai", 422, "pii_unsupported_content", "ChatGPT login requires Responses API")
            return await proxy(request, "openai", settings.chatgpt_upstream, path)
        return await proxy(request, "openai", settings.openai_upstream)

    async def health(_: Request) -> Response:
        return JSONResponse({"status": "ok", "detectors": [detector.name for detector in pipe.detectors]})

    @contextlib.asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        if not settings.llm_enabled and not settings.ner_enabled:
            log.warning("Only regex detection is enabled; names and addresses need a local LLM or NER")
        log.info(
            "proxy started",
            extra={
                "ner": settings.ner_enabled,
                "llm": settings.llm_enabled,
                "block_on_review": settings.proxy_block_on_review,
            },
        )
        try:
            yield
        finally:
            await client.aclose()

    routes = [
        Route("/health", health, methods=["GET"]),
        Route("/anthropic/v1/messages", anthropic_route, methods=["POST"]),
        Route("/anthropic/v1/messages/count_tokens", anthropic_route, methods=["POST"]),
        Route("/openai/v1/chat/completions", openai_route, methods=["POST"]),
        Route("/openai/v1/responses", openai_route, methods=["POST"]),
        Route("/openai/v1/responses/compact", openai_route, methods=["POST"]),
    ]
    return Starlette(routes=routes, lifespan=lifespan)


async def _stream(response: httpx.Response, provider: str, vault: Vault) -> AsyncIterator[bytes]:
    try:
        if provider in {"anthropic", "responses"}:
            a_transformer = (
                anthropic.StreamTransformer(vault) if provider == "anthropic" else responses.StreamTransformer(vault)
            )
            async for ev in events(response.aiter_lines()):
                if ev.data is None:
                    yield encode(ev.name, ev.raw)
                    continue
                for name, data in a_transformer.handle(ev.name, ev.data):
                    yield encode(name, data)
        else:
            o_transformer = openai.StreamTransformer(vault)
            async for ev in events(response.aiter_lines()):
                yield encode(ev.name, ev.raw if ev.data is None else o_transformer.handle(ev.data))
    finally:
        await response.aclose()
