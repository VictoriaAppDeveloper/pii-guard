"""Offline GLiNER2 loading with native DeBERTa classes and safetensors only.

Never call GLiNER2.from_pretrained: its encoder loader enables remote code and
its tokenizer loader does not forward offline options. Local snapshots must
contain the complete tokenizer and encoder config; custom architectures are
intentionally unsupported.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pii_guard.detectors.base import DetectorError

MODEL_CACHE = Path(__file__).resolve().parents[3] / ".cache" / "pii-models"
PINNED_MODELS = {
    "fastino/gliner2-multi-v1": ("multi", "ce747d79a8e362d3dee0b0b26d1201f7f1a8615a"),
    "fastino/gliner2-privacy-filter-PII-multi": ("pii", "1cb4166094dc58fa8d836429f060d6c95f62b495"),
}
REQUIRED_FILES = (
    "config.json",
    "encoder_config/config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "model.safetensors",
)
MAX_CONFIG_BYTES = 2 * 1024 * 1024


def _reject_dynamic(value: object) -> None:
    if isinstance(value, dict):
        if {"auto_map", "custom_pipelines", "trust_remote_code"} & value.keys():
            raise DetectorError("NER snapshots cannot contain dynamic code mappings or remote-code options")
        for item in value.values():
            _reject_dynamic(item)
    elif isinstance(value, list):
        for item in value:
            _reject_dynamic(item)


def _read_config(path: Path) -> dict[str, Any]:
    try:
        if path.stat().st_size > MAX_CONFIG_BYTES:
            raise DetectorError("NER snapshot config exceeds the size limit")
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise DetectorError("NER snapshot requires valid local JSON configuration") from exc
    if not isinstance(config, dict):
        raise DetectorError("NER snapshot configuration must be a JSON object")
    try:
        _reject_dynamic(config)
    except RecursionError as exc:
        raise DetectorError("NER snapshot configuration nesting exceeds the limit") from exc
    return config


def _snapshot(model_name: str) -> Path:
    directory = Path(model_name)
    if not directory.is_dir():
        pinned = PINNED_MODELS.get(model_name)
        if pinned is None:
            raise DetectorError("NER requires a complete local model snapshot; arbitrary Hub IDs are disabled")
        name, revision = pinned
        directory = MODEL_CACHE / name
        try:
            manifest = _read_config(directory / "benchmark-source.json")
        except DetectorError as exc:
            raise DetectorError(
                f"NER pinned snapshot is unavailable; prepare it explicitly with "
                f"uv run python scripts/download_benchmark_models.py --model {name}"
            ) from exc
        if manifest.get("repo_id") != model_name or manifest.get("revision") != revision:
            raise DetectorError("NER cached snapshot does not match the pinned model revision")
    directory = directory.resolve()
    if any(not (directory / name).is_file() for name in REQUIRED_FILES):
        raise DetectorError("NER requires a complete local snapshot with configs, tokenizer.json and model.safetensors")
    return directory


def load_local_model(model_name: str) -> Any:
    """Load a validated local span model without Hub dispatch or dynamic imports.

    Known Hub IDs resolve only to this project's explicitly downloaded pinned
    cache. Explicit paths support native local fine-tuned snapshots as well.
    Validation precedes importing optional neural libraries.
    """
    directory = _snapshot(model_name)
    config = _read_config(directory / "config.json")
    encoder = _read_config(directory / "encoder_config/config.json")
    tokenizer_config = _read_config(directory / "tokenizer_config.json")
    if config.get("model_type") != "extractor" or config.get("architecture", "span") != "span":
        raise DetectorError("NER supports only native GLiNER2 span snapshots")
    if encoder.get("model_type") != "deberta-v2":
        raise DetectorError("NER supports only native DeBERTa-v2 encoder snapshots")
    if tokenizer_config.get("tokenizer_class") not in {"DebertaV2Tokenizer", "DebertaV2TokenizerFast"}:
        raise DetectorError("NER supports only the native DeBERTa-v2 tokenizer")
    if any(key.endswith("_file") for key in tokenizer_config):
        raise DetectorError("NER tokenizer configuration cannot redirect local assets")
    for filename in ("special_tokens_map.json", "added_tokens.json"):
        if (directory / filename).is_file():
            _read_config(directory / filename)
    try:
        from gliner2 import GLiNER2
        from gliner2.configuration import ExtractorConfig
        from gliner2.models.loading import reconcile_encoder_embeddings
        from safetensors.torch import load_file
        from transformers import DebertaV2Config, DebertaV2Model, DebertaV2Tokenizer
    except ImportError as exc:
        raise DetectorError("NER is enabled but the locked `ner` extra is not installed") from exc

    try:
        # Concrete classes bypass AutoConfig/AutoModel dispatch, even if future
        # library versions change their trust_remote_code defaults.
        native_config = DebertaV2Config(**encoder)
        native_config._attn_implementation = "eager"
        encoder_factory: Callable[..., Any] = DebertaV2Model

        def native_encoder(*args: object, **kwargs: object) -> Any:
            return encoder_factory(native_config).float()

        local_class = type("LocalGLiNER2", (GLiNER2,), {"_load_encoder": staticmethod(native_encoder)})
        tokenizer = DebertaV2Tokenizer.from_pretrained(
            str(directory),
            local_files_only=True,
            token=False,
            trust_remote_code=False,
            tokenizer_file=str(directory / "tokenizer.json"),
        )
        config["model_name"] = str(directory)
        model = local_class(ExtractorConfig(**config), encoder_config=native_config, tokenizer=tokenizer)
        state = load_file(str(directory / "model.safetensors"), device="cpu")
        reconcile_encoder_embeddings(model, state)
        model.load_state_dict(state)
        model.config._name_or_path = str(directory)
        model.name_or_path = str(directory)
        model.eval()
        return model
    except Exception as exc:
        # Loading is an optional detector boundary; preserve the typed failure
        # without exposing arbitrary library messages (which can include paths).
        raise DetectorError("NER could not load the native local snapshot") from exc
