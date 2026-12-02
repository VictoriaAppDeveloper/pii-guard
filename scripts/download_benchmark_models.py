"""Download two pinned public model snapshots into this project's ignored cache.

This is the explicit online preparation step. It sends no corpus or credentials;
benchmark_models.py is the separate offline evaluation step. No repository code,
pickle weights, README files or instruction files are downloaded.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_REVISIONS = {
    "multi": ("fastino/gliner2-multi-v1", "ce747d79a8e362d3dee0b0b26d1201f7f1a8615a"),
    "pii": ("fastino/gliner2-privacy-filter-PII-multi", "1cb4166094dc58fa8d836429f060d6c95f62b495"),
}
MODEL_FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "spm.model",
    "encoder_config/*.json",
]


def main() -> int:
    """Fetch pinned weights and tokenizer assets without executing model code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*MODEL_REVISIONS, "all"], required=True)
    args = parser.parse_args()
    cache = ROOT / ".cache"
    os.environ.update(
        {
            "HF_HOME": str(cache / "huggingface"),
            "HF_HUB_CACHE": str(cache / "huggingface" / "hub"),
            "XDG_CACHE_HOME": str(cache),
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HUB_DISABLE_XET": "1",
            "HF_HUB_ETAG_TIMEOUT": "10",
            "HF_HUB_DOWNLOAD_TIMEOUT": "60",
        }
    )
    try:
        hub = importlib.import_module("huggingface_hub")
    except ImportError:
        parser.exit(1, "Install the project's locked ner extra before downloading models.\n")
    selected = list(MODEL_REVISIONS) if args.model == "all" else [args.model]
    for name in selected:
        repo, revision = MODEL_REVISIONS[name]
        destination = cache / "pii-models" / name
        print(f"Downloading {repo}@{revision} into {destination}", flush=True)
        hub.snapshot_download(
            repo_id=repo,
            revision=revision,
            local_dir=destination,
            allow_patterns=MODEL_FILES,
            max_workers=2,
            token=False,
            user_agent="Codex/pii-guard-local-benchmark",
            endpoint="https://huggingface.co",
        )
        manifest = {"repo_id": repo, "revision": revision, "allow_patterns": MODEL_FILES}
        (destination / "benchmark-source.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
