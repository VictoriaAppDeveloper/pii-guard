"""Explicit field hints for structured data, sharing the prose detector's rules."""

from __future__ import annotations

import json

from pii_guard.detectors.fields import fields
from pii_guard.types import Label

# Quoting makes every existing field rule accept the probe; the digits also
# satisfy government ID rules, and Bearer exercises Authorization handling.
FIELD_PROBE = '"Bearer 731928SyntheticValue"'
SCHEMA_FIELDS = frozenset({"parameters", "input_schema", "schema"})
SPECIFICATION_FIELDS = frozenset({"tools", "functions", "response_format", "text"})
SPECIFICATION_WRAPPERS = SPECIFICATION_FIELDS | {"function", "json_schema", "format"}
SCHEMA_LINKS = frozenset({"$ref", "$dynamicRef", "$recursiveRef"})
SCHEMA_REFERENCES = (
    frozenset(
        {"type", "format", "enum", "const", "required", "$ref", "$id", "$schema", "dependentRequired", "discriminator"}
    )
    | SCHEMA_LINKS
)
SCHEMA_MAPS = frozenset({"properties", "patternProperties", "$defs", "definitions", "dependentSchemas", "dependencies"})


def field_label(key: str) -> Label | None:
    """Classify an explicit field name without scanning unrelated numeric data."""
    prefix = json.dumps(key, ensure_ascii=False) + ": "
    return next((span.label for span in fields(prefix + FIELD_PROBE) if span.start >= len(prefix)), None)
