"""Terminal status for synchronous startup work, with elapsed time on stderr."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import cycle

TTY_INTERVAL_S = 0.1
LOG_INTERVAL_S = 5.0


@contextmanager
def status(message: str) -> Iterator[None]:
    """Show activity until work finishes; always stop the reporter before returning."""
    stream = sys.stderr
    terminal = stream.isatty()
    started = time.monotonic()
    stopped = threading.Event()
    frames = cycle("|/-\\")
    width = 0

    def render(outcome: str | None = None) -> None:
        nonlocal width
        elapsed = time.monotonic() - started
        detail = outcome or (next(frames) if terminal else "ожидание")
        line = f"pii-guard: {message} — {detail} ({elapsed:.1f} с)"
        if terminal:
            width = max(width, len(line))
            print("\r" + line.ljust(width), end="\n" if outcome else "", file=stream, flush=True)
        else:
            print(line, file=stream, flush=True)

    def report() -> None:
        interval = TTY_INTERVAL_S if terminal else LOG_INTERVAL_S
        while not stopped.wait(interval):
            render()

    render()
    reporter = threading.Thread(target=report, name="pii-startup-status", daemon=True)
    reporter.start()
    outcome = "готово"
    try:
        yield
    except (KeyboardInterrupt, SystemExit):
        outcome = "прервано"
        raise
    except BaseException:
        outcome = "ошибка"
        raise
    finally:
        stopped.set()
        reporter.join()
        render(outcome)
