"""The online preparation contract is tested without making network requests."""

from __future__ import annotations

import importlib
import json
import runpy
import sys
from pathlib import Path

import pytest


def test_pinned_downloads_are_anonymous_and_exclude_repository_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, object]] = []

    class FakeHub:
        def snapshot_download(self, **kwargs: object) -> None:
            calls.append(kwargs)
            destination = kwargs["local_dir"]
            assert isinstance(destination, Path)
            destination.mkdir(parents=True)

    script = Path(__file__).resolve().parents[1] / "scripts" / "download_benchmark_models.py"
    module = runpy.run_path(str(script))
    main = module["main"]
    main.__globals__["ROOT"] = tmp_path
    monkeypatch.setattr(sys, "argv", [str(script), "--model", "all"])
    real_import = importlib.import_module
    hub = FakeHub()

    def fake_import(name: str, package: str | None = None) -> object:
        return hub if name == "huggingface_hub" else real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    for key in (
        "HF_HOME",
        "HF_HUB_CACHE",
        "XDG_CACHE_HOME",
        "HF_HUB_DISABLE_TELEMETRY",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        "HF_HUB_DISABLE_XET",
        "HF_HUB_ETAG_TIMEOUT",
        "HF_HUB_DOWNLOAD_TIMEOUT",
    ):
        monkeypatch.setenv(key, "original")
    assert main() == 0
    assert len(calls) == 2
    for call in calls:
        assert call["token"] is False
        assert call["endpoint"] == "https://huggingface.co"
        assert "Codex" in str(call["user_agent"])
        revision = str(call["revision"])
        assert len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)
        patterns = call["allow_patterns"]
        assert isinstance(patterns, list)
        assert "model.safetensors" in patterns
        assert not any(pattern.endswith((".py", ".bin", ".md")) for pattern in patterns)
        destination = call["local_dir"]
        assert isinstance(destination, Path) and destination.is_relative_to(tmp_path / ".cache")
        manifest = json.loads((destination / "benchmark-source.json").read_text())
        assert manifest["repo_id"] == call["repo_id"]
        assert manifest["revision"] == revision
