"""Neural NER detector on GLiNER2 (optional `ner` extra, runs on CPU).

The default model officially covers en/fr/es/de/it/pt/nl; other languages work only
partially, so the LLM layer is the safety net for them.
"""

from __future__ import annotations

import threading
from typing import Any

from pii_guard.detectors.base import DetectorError
from pii_guard.detectors.chunking import chunks, locate, shift
from pii_guard.types import Label, Span

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 120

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

    def __init__(self, model_name: str, min_score: float) -> None:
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
            self._model = GLiNER2.from_pretrained(self._model_name)
        return self._model

    def detect(self, text: str) -> list[Span]:
        spans: list[Span] = []
        with self._lock:
            model = self._load()
            for offset, chunk in chunks(text, CHUNK_SIZE, CHUNK_OVERLAP):
                result = model.extract_entities(
                    chunk,
                    list(LABEL_MAP),
                    threshold=self._min_score,
                    include_confidence=True,
                    include_spans=True,
                )
                spans.extend(shift(self._parse(chunk, result), offset))
        return spans

    def _parse(self, chunk: str, result: dict[str, Any]) -> list[Span]:
        spans: list[Span] = []
        for raw_label, items in result.get("entities", {}).items():
            label = LABEL_MAP.get(raw_label)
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
