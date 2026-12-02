"""Frozen local benchmark schemas and deterministic experiment metadata."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pii_guard.detectors.ner import LABEL_MAP
from pii_guard.types import Label

SCHEMA_NAMES = ("production", "sensitive-v1")
SENSITIVE_DESCRIPTIONS = {
    "medical_condition": "A person's diagnosis, illness or mental health condition, with the words asserting "
    "that the person has it; exclude general educational mentions.",
    "medical_treatment": "A person's statement about receiving medical or mental health treatment, including "
    "the treatment and what it is for.",
    "personal_financial_situation": "A person's debt, arrears, bankruptcy or other private financial difficulty, "
    "including the amount if present.",
    "indirect_personal_identifier": "A distinctive combination of a person's role, workplace, location or event "
    "that could identify that person, including relevant qualifiers.",
}
MAX_CONFIG_BYTES = 1024 * 1024


def schema_definition(name: str) -> tuple[dict[str, Label], dict[str, str]]:
    """Return independent copies of the named, fixed benchmark schema."""
    if name not in SCHEMA_NAMES:
        raise ValueError("unknown benchmark schema")
    labels = dict(LABEL_MAP)
    descriptions = dict(SENSITIVE_DESCRIPTIONS) if name == "sensitive-v1" else {}
    labels.update(dict.fromkeys(descriptions, Label.OTHER))
    return labels, descriptions


def schema_metadata(name: str) -> dict[str, Any]:
    """Fingerprint the schema name, entity order, canonical mapping and descriptions."""
    labels, descriptions = schema_definition(name)
    definition = {
        "schema_name": name,
        "schema": list(labels),
        "label_map": {key: value.value for key, value in labels.items()},
        "schema_descriptions": descriptions,
    }
    encoded = json.dumps(definition, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return {**definition, "schema_sha256": hashlib.sha256(encoded).hexdigest()}


def checkpoint_limits(directory: Path) -> dict[str, int | None]:
    """Read max_width without importing a model or executing checkpoint code."""
    path = directory / "config.json"
    if not path.is_file():
        return {"max_width": None}
    if path.stat().st_size > MAX_CONFIG_BYTES:
        raise ValueError("checkpoint config exceeds size limit")
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("checkpoint config must be an object")
    width = config.get("max_width")
    if width is not None and (type(width) is not int or width < 1):
        raise ValueError("checkpoint max_width must be a positive integer")
    return {"max_width": width}
