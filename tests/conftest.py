"""Shared fixtures. All personal data in tests is fabricated."""

from __future__ import annotations

import pytest

from pii_guard.config import Settings
from pii_guard.engine.lists import TermLists
from pii_guard.engine.pipeline import Pipeline


def inn10(prefix: str) -> str:
    """Build a checksum-valid 10-digit INN from 9 arbitrary digits."""
    weights = (2, 4, 10, 3, 5, 9, 4, 6, 8)
    check = sum(int(d) * w for d, w in zip(prefix, weights, strict=True)) % 11 % 10
    return prefix + str(check)


def snils(prefix: str) -> str:
    """Build a checksum-valid SNILS from 9 digits (> 001001998)."""
    total = sum(int(d) * (9 - i) for i, d in enumerate(prefix))
    if total > 101:
        total %= 101
    check = 0 if total in (100, 101) else total
    return f"{prefix[:3]}-{prefix[3:6]}-{prefix[6:]} {check:02d}"


@pytest.fixture
def settings() -> Settings:
    return Settings(cache_size=0)


@pytest.fixture
def pipeline(settings: Settings) -> Pipeline:
    return Pipeline(settings, lists=TermLists())
