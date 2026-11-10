"""Interactive manual review of doubtful findings in the terminal."""

from __future__ import annotations

import sys
from typing import TextIO

from pii_guard.types import Finding

CONTEXT_CHARS = 40
HIGHLIGHT = "\033[1;33m{}\033[0m"
PROMPT = "  mask? [Y]es (default) / [n]o / [a]ll remaining yes / [s]kip remaining (no): "


def _snippet(f: Finding, text: str, color: bool) -> str:
    before = text[max(0, f.start - CONTEXT_CHARS) : f.start]
    after = text[f.end : f.end + CONTEXT_CHARS]
    middle = HIGHLIGHT.format(f.text) if color else f">>{f.text}<<"
    return (before + middle + after).replace("\n", " ⏎ ")


def _open_tty() -> tuple[TextIO, bool]:
    """Read answers from the terminal even when the data itself comes from stdin."""
    try:
        return open("/dev/tty", encoding="utf-8"), True
    except OSError:
        return sys.stdin, False


def interactive(review: list[Finding], text: str) -> set[int]:
    """Ask per finding; unanswerable (no terminal) means fail-closed: mask everything."""
    tty, owned = _open_tty()
    if not tty.isatty():
        if owned:
            tty.close()
        print("pii-guard: no terminal for review, masking all doubtful cases", file=sys.stderr)
        return set(range(len(review)))
    color = sys.stderr.isatty()
    approved: set[int] = set()
    try:
        print(f"\npii-guard: {len(review)} doubtful case(s) to review", file=sys.stderr)
        for idx, f in enumerate(review):
            sources = ",".join(sorted(f.sources))
            print(f"\n[{idx + 1}/{len(review)}] {f.label} score={f.score:.2f} via {sources}", file=sys.stderr)
            if f.reason:
                print(f"  why: {f.reason}", file=sys.stderr)
            print(f"  …{_snippet(f, text, color)}…", file=sys.stderr)
            print(PROMPT, end="", file=sys.stderr, flush=True)
            answer = tty.readline().strip().lower()
            if answer == "a":
                approved.update(range(idx, len(review)))
                break
            if answer == "s":
                break
            if answer in ("y", "yes", "д", "да", ""):
                approved.add(idx)
    finally:
        if owned:
            tty.close()
    return approved
