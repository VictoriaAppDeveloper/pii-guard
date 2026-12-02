"""Neural NER detector on GLiNER2 (optional `ner` extra, runs on CPU).

The default model officially covers en/fr/es/de/it/pt/nl; other languages work only
partially, so the LLM layer is the safety net for them.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from collections.abc import Mapping
from itertools import pairwise
from pathlib import Path
from typing import Any

from pii_guard.detectors.base import DetectorError
from pii_guard.detectors.chunking import chunks, locate, shift
from pii_guard.types import Label, Span

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 120
MAX_ENTITY_TYPES = 64
MAX_ENTITY_NAME_LENGTH = 128
MAX_DESCRIPTION_LENGTH = 2048
MAX_NAME_WORD_LENGTH = 64
ADJACENT_NAME = re.compile(rf"[^\S\r\n]+([^\W\d_]{{2,{MAX_NAME_WORD_LENGTH}}})")


def _name_continuation(character: str) -> bool:
    """Reject partial words, including decomposed letters and compound names."""
    return (
        character.isalnum()
        or character == "_"
        or character in "'’ʼ"
        or unicodedata.category(character).startswith("M")
        or unicodedata.category(character) == "Pd"
    )


LABEL_MAP: dict[str, Label] = {
    "person": Label.PERSON,
    "full_name": Label.PERSON,
    "first_name": Label.PERSON,
    "last_name": Label.PERSON,
    "date_of_birth": Label.DATE,
    "email": Label.EMAIL,
    "phone_number": Label.PHONE,
    "address": Label.ADDRESS,
    "street_address": Label.ADDRESS,
    "postal_code": Label.ADDRESS,
    "national_id_number": Label.GOV_ID,
    "passport_number": Label.GOV_ID,
    "drivers_license_number": Label.GOV_ID,
    "tax_id": Label.GOV_ID,
    "iban": Label.FINANCIAL,
    "bank_account": Label.FINANCIAL,
    "payment_card": Label.FINANCIAL,
    "username": Label.USERNAME,
    "ip_address": Label.IP,
    "password": Label.SECRET,
    "api_key": Label.SECRET,
    "access_token": Label.SECRET,
}


class NerDetector:
    """Wraps a GLiNER2 model. The model is loaded lazily on first use."""

    name = "ner"

    def __init__(
        self,
        model_name: str,
        min_score: float,
        *,
        label_map: Mapping[str, Label] | None = None,
        entity_descriptions: Mapping[str, str] | None = None,
        adapter_dir: Path | None = None,
    ) -> None:
        labels = LABEL_MAP if label_map is None else label_map
        descriptions = {} if entity_descriptions is None else entity_descriptions
        if not 1 <= len(labels) <= MAX_ENTITY_TYPES:
            raise ValueError("label_map must contain 1..64 entity types")
        if any(
            not isinstance(key, str)
            or not key.strip()
            or len(key) > MAX_ENTITY_NAME_LENGTH
            or not isinstance(value, Label)
            for key, value in labels.items()
        ):
            raise ValueError("label_map requires bounded nonempty names and canonical Label values")
        if len(descriptions) > len(labels) or any(
            key not in labels or not isinstance(value, str) or not value.strip() or len(value) > MAX_DESCRIPTION_LENGTH
            for key, value in descriptions.items()
        ):
            raise ValueError("entity_descriptions must describe known entity types with bounded nonempty text")
        if adapter_dir is not None:
            if not Path(model_name).is_dir():
                raise ValueError("an adapter requires an existing local base model directory")
            adapter_dir = validate_adapter_dir(adapter_dir)
        self._adapter_dir = adapter_dir
        self._label_map = dict(labels)
        self._entity_descriptions = dict(descriptions)
        self._model_name = model_name
        self._min_score = min_score
        self._model: Any = None
        # One model instance is not guaranteed thread-safe; serialize inference.
        self._lock = threading.Lock()

    def _load(self) -> Any:
        if self._model is None:
            try:
                from gliner2 import GLiNER2
            except ImportError as exc:
                raise DetectorError("NER is enabled but the `ner` extra is not installed") from exc
            if self._adapter_dir is None:
                self._model = GLiNER2.from_pretrained(self._model_name)
            else:
                from peft import PeftModel

                base = GLiNER2.from_pretrained(self._model_name, local_files_only=True, token=False)
                self._model = PeftModel.from_pretrained(
                    base, str(self._adapter_dir), is_trainable=False, local_files_only=True, token=False
                )
                self._model.eval()
        return self._model

    def detect(self, text: str) -> list[Span]:
        with self._lock:
            return self._extract(text, self._load())

    def _extract(self, text: str, model: Any) -> list[Span]:
        """Extract with an already loaded model; the caller owns its inference lock."""
        spans: list[Span] = []
        for offset, chunk in chunks(text, CHUNK_SIZE, CHUNK_OVERLAP):
            result = model.extract_entities(
                chunk,
                (
                    {
                        name: {"description": self._entity_descriptions[name]}
                        if name in self._entity_descriptions
                        else {}
                        for name in self._label_map
                    }
                    if self._entity_descriptions
                    else list(self._label_map)
                ),
                threshold=self._min_score,
                include_confidence=True,
                include_spans=True,
            )
            spans.extend(shift(self._parse(chunk, result), offset))
        return spans

    def _bridge_split_names(self, text: str, spans: list[Span]) -> list[Span]:
        """Add conservative name coverage without modifying raw model predictions."""
        eligible = sorted(
            (span for span in spans if span.label is Label.PERSON and span.reason in {"first_name", "last_name"}),
            key=lambda span: (span.start, span.end),
        )
        completed: list[Span] = []
        bridged: set[tuple[int, int]] = set()
        first_keys = sorted({(span.start, span.end) for span in eligible if span.reason == "first_name"})
        first_indices = {key: index for index, key in enumerate(first_keys)}
        preceding_ends: list[int] = []
        maximum_end = -1
        for _, end in first_keys:
            preceding_ends.append(maximum_end)
            maximum_end = max(maximum_end, end)
        for left, right in pairwise(eligible):
            if left.reason != "first_name" or right.reason != "last_name" or left.end >= right.start:
                continue
            if not (
                0 <= left.start < left.end < right.start < right.end <= len(text)
                and 2 <= left.end - left.start <= MAX_NAME_WORD_LENGTH
                and 2 <= right.end - right.start <= MAX_NAME_WORD_LENGTH
            ):
                continue
            if (left.start and _name_continuation(text[left.start - 1])) or (
                right.end < len(text) and _name_continuation(text[right.end])
            ):
                continue
            gap = text[left.end : right.start]
            if not gap[0].isspace() or not gap[-1].isspace() or "\n" in gap or "\r" in gap:
                continue
            middle = gap.split()
            if len(middle) != 1:
                continue
            words = (text[left.start : left.end], middle[0], text[right.start : right.end])
            if not all(2 <= len(word) <= MAX_NAME_WORD_LENGTH and word.isalpha() and word.istitle() for word in words):
                continue
            completed.append(
                Span(
                    left.start,
                    right.end,
                    Label.PERSON,
                    min(left.score, right.score),
                    self.name,
                    "split_first_last_name",
                )
            )
            bridged.add((left.start, left.end))
        seen: set[tuple[int, int]] = set()
        for first in eligible:
            key = (first.start, first.end)
            if first.reason != "first_name" or key in bridged or key in seen:
                continue
            seen.add(key)
            if not (0 <= first.start < first.end <= len(text) and 2 <= first.end - first.start <= MAX_NAME_WORD_LENGTH):
                continue
            word = text[first.start : first.end]
            if not (2 <= len(word) <= MAX_NAME_WORD_LENGTH and word.isalpha() and word.istitle()):
                continue
            if first.start and _name_continuation(text[first.start - 1]):
                continue
            adjacent = ADJACENT_NAME.match(text, first.end)
            if adjacent is None:
                continue
            surname = adjacent.group(1)
            end = adjacent.end()
            if not surname.isalpha() or not surname.istitle():
                continue
            if end < len(text) and _name_continuation(text[end]):
                continue
            index = first_indices[key]
            if preceding_ends[index] > first.start or (index + 1 < len(first_keys) and first_keys[index + 1][0] < end):
                continue
            following = ADJACENT_NAME.match(text, end)
            if following is not None and following.group(1).isalpha() and following.group(1).istitle():
                continue
            completed.append(
                Span(first.start, end, Label.PERSON, first.score, self.name, "first_name_with_adjacent_surname")
            )
        return completed

    def _parse(self, chunk: str, result: dict[str, Any]) -> list[Span]:
        spans: list[Span] = []
        for raw_label, items in result.get("entities", {}).items():
            label = self._label_map.get(raw_label)
            if label is None:
                continue
            for item in items:
                fragment = str(item.get("text", ""))
                score = float(item.get("confidence", 0.0))
                hint = item.get("start")
                # Offsets are verified against the text instead of trusted blindly.
                for start, end in locate(chunk, fragment, hint if isinstance(hint, int) else None):
                    spans.append(Span(start, end, label, score, self.name, raw_label))
        return spans


def validate_adapter_dir(directory: Path) -> Path:
    """Require native local PEFT config and safetensors weights before loading."""
    directory = directory.resolve()
    if not directory.is_dir() or any(
        not (directory / name).is_file() for name in ("adapter_config.json", "adapter_model.safetensors")
    ):
        raise ValueError("adapter-dir requires native local PEFT config and safetensors weights")
    return directory
