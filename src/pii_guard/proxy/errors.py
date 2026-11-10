"""Errors in each provider's own format, so SDKs surface the message to the user."""

from __future__ import annotations

from typing import Any

from starlette.responses import JSONResponse


def error_response(
    provider: str, status: int, code: str, message: str, extra: dict[str, Any] | None = None
) -> JSONResponse:
    if provider == "anthropic":
        error: dict[str, Any] = {"type": code, "message": message, **(extra or {})}
        return JSONResponse({"type": "error", "error": error}, status_code=status)
    body = {"error": {"message": message, "type": code, "code": code, **(extra or {})}}
    return JSONResponse(body, status_code=status)
