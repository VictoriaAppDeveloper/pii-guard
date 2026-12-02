"""Schema conditioning tests inject a fake model without neural dependencies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pii_guard.benchmark_schema import SENSITIVE_DESCRIPTIONS, schema_definition
from pii_guard.detectors.ner import LABEL_MAP, NerDetector
from pii_guard.types import Label


class FakeModel:
    def __init__(self) -> None:
        self.schemas: list[object] = []

    def extract_entities(self, text: str, entity_types: object, **kwargs: object) -> dict[str, Any]:
        self.schemas.append(entity_types)
        assert kwargs == {"threshold": 0.35, "include_confidence": True, "include_spans": True}
        return {"entities": {"medical_condition": [{"text": "has fictional flu", "start": 5, "confidence": 0.8}]}}


def test_descriptions_reach_inference_and_custom_label_parses_offsets() -> None:
    labels, descriptions = schema_definition("sensitive-v1")
    detector = NerDetector("fake", 0.35, label_map=labels, entity_descriptions=descriptions)
    fake = FakeModel()
    detector._model = fake
    spans = detector.detect("Mira has fictional flu.")
    assert len(spans) == 1
    assert (spans[0].start, spans[0].end, spans[0].label) == (5, 22, Label.OTHER)
    assert spans[0].reason == "medical_condition"
    assert fake.schemas == [
        {name: {"description": descriptions[name]} if name in descriptions else {} for name in labels}
    ]


def test_constructor_copies_maps_and_keeps_defaults_isolated() -> None:
    original = dict(LABEL_MAP)
    labels = {"medical_condition": Label.OTHER}
    descriptions = {"medical_condition": "Synthetic condition"}
    custom = NerDetector("fake", 0.35, label_map=labels, entity_descriptions=descriptions)
    labels.clear()
    descriptions.clear()
    default = NerDetector("fake", 0.35)
    other = NerDetector("fake", 0.35)
    custom._model = fake = FakeModel()
    default._model = default_fake = FakeModel()
    custom.detect("Mira has fictional flu.")
    assert fake.schemas == [{"medical_condition": {"description": "Synthetic condition"}}]
    assert default.detect("Mira has fictional flu.") == []
    assert default_fake.schemas == [list(original)]
    assert original == LABEL_MAP
    assert default._label_map is not other._label_map
    assert default._entity_descriptions is not other._entity_descriptions


@pytest.mark.parametrize("descriptions", [{"unknown": "A description"}, {"person": ""}, {"person": "x" * 2049}])
def test_invalid_descriptions(descriptions: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="entity_descriptions"):
        NerDetector("fake", 0.35, entity_descriptions=descriptions)


@pytest.mark.parametrize("labels", [{}, {str(i): Label.OTHER for i in range(65)}, {"x" * 129: Label.OTHER}])
def test_bounded_label_map(labels: dict[str, Label]) -> None:
    with pytest.raises(ValueError, match="label_map"):
        NerDetector("fake", 0.35, label_map=labels)


def test_frozen_sensitive_schema_extends_original_types() -> None:
    labels, descriptions = schema_definition("sensitive-v1")
    assert list(labels)[:22] == list(LABEL_MAP)
    assert len(labels) == 26
    assert len(descriptions) == 4
    assert all(labels[name] is Label.OTHER for name in descriptions)
    assert descriptions == SENSITIVE_DESCRIPTIONS
    labels.clear()
    descriptions.clear()
    assert len(schema_definition("sensitive-v1")[0]) == 26


def test_local_native_adapter_loads_on_base_before_inference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from types import SimpleNamespace

    base = tmp_path / "base"
    base.mkdir()
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"fake")
    events: list[tuple[str, object, dict[str, object]]] = []
    fake = FakeModel()

    class Loader:
        @staticmethod
        def from_pretrained(path: str, **kwargs: object) -> FakeModel:
            events.append(("base", path, kwargs))
            return fake

    class Adapter:
        @staticmethod
        def from_pretrained(model: object, path: str, **kwargs: object) -> object:
            assert model is fake
            events.append(("adapter", path, kwargs))
            return SimpleNamespace(extract_entities=fake.extract_entities, eval=lambda: None)

    monkeypatch.setitem(sys.modules, "gliner2", SimpleNamespace(GLiNER2=Loader))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=Adapter))
    detector = NerDetector(str(base), 0.35, adapter_dir=adapter)
    detector.detect("Mira has fictional flu.")
    assert events == [
        ("base", str(base), {"local_files_only": True, "token": False}),
        ("adapter", str(adapter.resolve()), {"is_trainable": False, "local_files_only": True, "token": False}),
    ]


def test_adapter_requires_local_base_and_native_weights(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="local base"):
        NerDetector("remote/model", 0.35, adapter_dir=tmp_path)
    with pytest.raises(ValueError, match="native local PEFT"):
        NerDetector(str(tmp_path), 0.35, adapter_dir=tmp_path)
