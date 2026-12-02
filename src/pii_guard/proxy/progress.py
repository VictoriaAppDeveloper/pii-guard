"""Report slow masking separately from the wait for an upstream response."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

from pii_guard.proxy.session import MaskSession

log = logging.getLogger("pii_guard.proxy")
PROGRESS_INTERVAL_S = 5.0


@asynccontextmanager
async def masking_status(session: MaskSession, rid: str, provider: str) -> AsyncIterator[None]:
    """Report only counters while masking; always cancel the reporter on exit."""
    started = time.monotonic()

    async def report() -> None:
        while True:
            await asyncio.sleep(PROGRESS_INTERVAL_S)
            log.info(
                "masking progress",
                extra={
                    "rid": rid,
                    "provider": provider,
                    "elapsed_ms": int((time.monotonic() - started) * 1000),
                    **session.stats,
                },
            )

    reporter = asyncio.create_task(report(), name="pii-masking-status")
    try:
        yield
    finally:
        reporter.cancel()
        with suppress(asyncio.CancelledError):
            await reporter
