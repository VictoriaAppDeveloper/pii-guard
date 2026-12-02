"""Pilot invariants tested with synthetic records and fake training libraries."""

from __future__ import annotations

import importlib.metadata
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pii_guard import training_pilot as pilot
from pii_guard.benchmark_schema import SENSITIVE_DESCRIPTIONS, schema_definition


def splitter(text: str, lower: bool = True) -> list[tuple[str, int, int]]:
    return [(match.group(), match.start(), match.end()) for match in re.finditer(r"\w+|[^\w\s]", text)]


def row() -> dict[str, Any]:
    return {
        "id": "synthetic-1",
        "lang": "en",
        "group": "full_name:positive",
        "text": "Mira Vale reads books.",
        "pii": [{"label": "PERSON", "entity_type": "full_name", "text": "Mira Vale", "start": 0, "end": 9}],
        "keep": ["books"],
    }


def complete_row() -> dict[str, Any]:
    record = row()
    record.update(supervision_policy=pilot.COMPLETE_QUERY_POLICY, query_types=list(SENSITIVE_DESCRIPTIONS))
    return record


@pytest.mark.parametrize("positive", [True, False])
@pytest.mark.parametrize("kind", ["full_name", "person", "email", "password", "api_key", "access_token"])
def test_complete_policy_queries_all_four_and_ignores_core_gold(positive: bool, kind: str) -> None:
    record = complete_row()
    record["group"] = f"{kind}:positive"
    record["pii"][0].update(entity_type=kind, label=schema_definition("sensitive-v1")[0][kind].value)
    if not positive:
        record.update(group="public:negative", pii=[])
    payload = pilot.example_payload(record, splitter)
    assert payload["entities"] == {key: [] for key in SENSITIVE_DESCRIPTIONS}
    assert payload["entity_descriptions"] == SENSITIVE_DESCRIPTIONS


def test_complete_policy_keeps_cross_medical_overlapping_gold() -> None:
    record = complete_row()
    record.update(group="medical_treatment:positive", text="Treated for fictional diabetes.", keep=[])
    record["pii"] = [
        {"label": "OTHER", "entity_type": kind, "text": record["text"][:-1], "start": 0, "end": 30}
        for kind in ("medical_treatment", "medical_condition")
    ]
    payload = pilot.example_payload(record, splitter)
    assert len(payload["entities"]["medical_condition"]) == 1
    assert payload["entities"]["medical_treatment"] == payload["entities"]["medical_condition"]
    record["pii"].append(dict(record["pii"][0]))
    with pytest.raises(ValueError, match="overlapping"):
        pilot.example_payload(record, splitter)
    record["pii"].pop()
    record.pop("supervision_policy")
    record.pop("query_types")
    with pytest.raises(ValueError):
        pilot.example_payload(record, splitter)


@pytest.mark.parametrize("queries", [None, [], ["medical_condition"], list(reversed(SENSITIVE_DESCRIPTIONS))])
def test_complete_policy_rejects_wrong_queries(queries: object) -> None:
    record = complete_row()
    record["query_types"] = queries
    with pytest.raises(ValueError, match="query_types"):
        pilot.example_payload(record, splitter)


@pytest.mark.parametrize("group", ["email:positive", "full_name:negative", "unknown:positive"])
def test_complete_policy_rejects_group_mismatches(group: str) -> None:
    record = complete_row()
    record["group"] = group
    with pytest.raises(ValueError):
        pilot.example_payload(record, splitter)


@pytest.mark.parametrize("mutation", ["offset", "label", "width", "boundary"])
def test_complete_policy_validates_unqueried_core_gold(mutation: str) -> None:
    record = complete_row()
    span = record["pii"][0]
    if mutation == "offset":
        span["end"] = 10
    elif mutation == "label":
        span["label"] = "EMAIL"
    elif mutation == "width":
        record.update(text="a,b,c,d,e reads books.")
        span.update(text="a,b,c,d,e", start=0, end=9)
    else:
        span.update(text="ira Vale", start=1, end=9)
    with pytest.raises(ValueError):
        pilot.example_payload(record, splitter)


def test_unknown_policy_and_mixed_training_split_are_rejected(tmp_path: Path) -> None:
    record = complete_row()
    record["supervision_policy"] = "unknown"
    with pytest.raises(ValueError, match="supervision_policy"):
        pilot.example_payload(record, splitter)
    legacy = row()
    legacy["id"] = "legacy"
    train = tmp_path / "train.jsonl"
    train.write_text("\n".join(json.dumps(value) for value in [complete_row(), legacy]))
    with pytest.raises(ValueError, match="cannot mix"):
        pilot.load_records(train)


def test_gold_and_negatives_query_only_supervised_type() -> None:
    record = row()
    payload = pilot.example_payload(record, splitter)
    assert payload["entities"] == {"full_name": [{"text": "Mira Vale", "start": 0, "end": 9}]}
    assert payload["entity_descriptions"] == {}
    record["pii"] = []
    record["group"] = "full_name:negative"
    assert pilot.example_payload(record, splitter)["entities"] == {"full_name": []}


def test_person_aliases_are_not_declared_as_negatives() -> None:
    record = row()
    record["group"] = "person:positive"
    record["pii"][0]["entity_type"] = "person"
    payload = pilot.example_payload(record, splitter)
    assert list(payload["entities"]) == ["person"]
    assert not {"full_name", "first_name", "last_name"}.intersection(payload["entities"])
    assert payload["entity_descriptions"] == {}


def test_treatment_does_not_assert_condition_is_absent() -> None:
    record = row()
    record.update(group="medical_treatment:positive", text="Treated for fictional diabetes; reads books.")
    record["pii"] = [
        {
            "label": "OTHER",
            "entity_type": "medical_treatment",
            "text": "Treated for fictional diabetes",
            "start": 0,
            "end": 30,
        }
    ]
    payload = pilot.example_payload(record, splitter)
    assert list(payload["entities"]) == ["medical_treatment"]
    assert list(payload["entity_descriptions"]) == ["medical_treatment"]
    assert "medical_condition" not in payload["entities"]
    assert "medical_condition" not in payload["entity_descriptions"]
    record.update(group="medical_treatment:negative", pii=[])
    negative = pilot.example_payload(record, splitter)
    assert negative["entities"] == {"medical_treatment": []}
    assert list(negative["entity_descriptions"]) == ["medical_treatment"]


def test_public_controls_query_exactly_six_types() -> None:
    record = row()
    record.update(group="public:negative", pii=[])
    payload = pilot.example_payload(record, splitter)
    assert list(payload["entities"]) == list(pilot.SUPERVISED_TYPES)
    assert len(payload["entities"]) == 6
    assert all(values == [] for values in payload["entities"].values())
    assert set(payload["entity_descriptions"]) == set(pilot.SUPERVISED_TYPES) - {"person", "email"}


def test_explicit_negative_queries_cover_aliases_without_changing_legacy_records() -> None:
    record = row()
    record.update(group="public:negative", pii=[], query_types=list(schema_definition("sensitive-v1")[0]))
    payload = pilot.example_payload(record, splitter)
    assert len(payload["entities"]) == 26
    assert all(values == [] for values in payload["entities"].values())
    assert {"person", "full_name", "first_name", "last_name", "api_key"} <= payload["entities"].keys()
    record["group"] = "disease:negative"
    assert len(pilot.example_payload(record, splitter)["entities"]) == 26
    record.pop("query_types")
    record["group"] = "public:negative"
    assert len(pilot.example_payload(record, splitter)["entities"]) == 6


@pytest.mark.parametrize("queries", [[], ["person", "person"], ["unknown"], None, "person", [1]])
def test_explicit_queries_reject_malformed_lists(queries: object) -> None:
    record = row()
    record.update(group="public:negative", pii=[], query_types=queries)
    with pytest.raises(ValueError, match="query_types"):
        pilot.example_payload(record, splitter)


def test_explicit_positive_queries_cannot_add_unannotated_negative_aliases() -> None:
    record = row()
    record["query_types"] = ["full_name", "person"]
    with pytest.raises(ValueError, match="positive query_types"):
        pilot.example_payload(record, splitter)
    record["query_types"] = ["full_name"]
    assert list(pilot.example_payload(record, splitter)["entities"]) == ["full_name"]


@pytest.mark.parametrize(
    "group, positive",
    [
        ("person:negative", True),
        ("full_name:positive", False),
        ("email:positive", True),
        ("public:positive", False),
        ("unknown:negative", False),
        ("public:negative:email", False),
    ],
)
def test_query_policy_rejects_wrong_group_polarity_and_types(group: str, positive: bool) -> None:
    record = row()
    record["group"] = group
    if not positive:
        record["pii"] = []
    with pytest.raises(ValueError):
        pilot.example_payload(record, splitter)


@pytest.mark.parametrize("mutation", ["offset", "label", "unknown", "overlap", "width", "boundary"])
def test_unrepresentable_or_malformed_gold_is_rejected(mutation: str) -> None:
    record = row()
    span = record["pii"][0]
    if mutation == "offset":
        span["end"] = 10
    elif mutation == "label":
        span["label"] = "EMAIL"
    elif mutation == "unknown":
        span["entity_type"] = "fictional_unknown"
    elif mutation == "overlap":
        record["pii"].append(dict(span))
    elif mutation == "width":
        record["text"] = "a,b,c,d,e reads books."
        span.update(text="a,b,c,d,e", start=0, end=9)
    else:
        span.update(text="ira Vale", start=1, end=9)
    with pytest.raises(ValueError):
        pilot.example_payload(record, splitter)


def test_preflight_bounds_splits_and_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pilot, "ROOT", tmp_path)
    model = tmp_path / "base"
    model.mkdir()
    (model / "config.json").write_text('{"max_width": 8}')
    train = tmp_path / "train.jsonl"
    train.write_text(json.dumps(row()))
    output = tmp_path / ".cache" / "fresh"
    pilot.validate_paths(model, train, output, 2)
    for steps in (0, 501):
        with pytest.raises(ValueError, match="max_steps"):
            pilot.validate_paths(model, train, output, steps)
    with pytest.raises(ValueError, match=r"project \.cache"):
        pilot.validate_paths(model, train, tmp_path / "outside", 2)
    heldout = tmp_path / "validation.jsonl"
    heldout.write_text(json.dumps(row()))
    with pytest.raises(ValueError, match=r"train\.jsonl"):
        pilot.validate_paths(model, heldout, output, 2)
    output.mkdir(parents=True)
    (output / "artifact").write_text("existing")
    with pytest.raises(ValueError, match="new or empty"):
        pilot.validate_paths(model, train, output, 2)


def test_config_is_bounded_and_frozen(tmp_path: Path) -> None:
    options = pilot.training_options(tmp_path, 4, 180, 20261116)
    assert options["num_epochs"] == 45
    assert options["max_steps"] == 180
    assert options["lora_target_modules"] == ["encoder.query", "encoder.value", "span_rep", "count_embed", "count_pred"]
    assert options["lora_r"] == 8 and options["lora_alpha"] == 16
    assert options["eval_strategy"] == "no" and not options["save_best"]
    assert options["strict_training"] and not options["allow_invalid_samples"]
    assert options["fp16"] is options["bf16"] is False
    assert options["encoder_lr"] == 1e-4 and options["task_lr"] == 3e-4


@pytest.mark.parametrize("policy", ["legacy", "explicit", "complete"])
def test_fake_training_validates_before_trainer_and_reports_final(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    events: list[str] = []
    monkeypatch.setattr(pilot, "ROOT", tmp_path)
    monkeypatch.setattr(pilot, "configure_offline", lambda: events.append("offline"))
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "fake")
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text('{"max_width":8}')
    train = tmp_path / "train.jsonl"
    record = row()
    if policy == "explicit":
        record.update(group="public:negative", pii=[], query_types=list(schema_definition("sensitive-v1")[0]))
    elif policy == "complete":
        record = complete_row()
    expected_queries = list(pilot.training_query_types(record))
    train.write_text(json.dumps(record))
    output = tmp_path / ".cache" / "pilot"

    class Model:
        processor = SimpleNamespace(tokenizer="fake", token_pooling="first", word_splitter=splitter)

        @classmethod
        def from_pretrained(cls, path: str, **kwargs: object) -> Model:
            assert events == ["offline"]
            assert kwargs == {"local_files_only": True, "token": False}
            return cls()

        def to(self, device: str) -> Model:
            assert device == "cpu"
            return self

        def float(self) -> Model:
            return self

        def parameters(self) -> list[object]:
            return []

    class Dataset:
        def __init__(self, examples: object) -> None:
            pass

        def validate(self) -> dict[str, int]:
            events.append("validated")
            return {"valid": 1, "invalid": 0}

    @dataclass
    class Sampling:
        remove_entities_prob: float
        shuffle_entities: bool
        remove_entity_prob: float
        synthetic_entity_label_prob: float

    class Trainer:
        def __init__(self, model: Model, config: SimpleNamespace, processor: SimpleNamespace) -> None:
            assert events == ["offline", "validated"]
            assert processor.sampling_config.synthetic_entity_label_prob == 0
            self.model = model

        def train(self, *, train_data: list[SimpleNamespace]) -> dict[str, object]:
            assert len(train_data) == 1 and list(train_data[0].entities) == expected_queries
            final = output / "final"
            final.mkdir(parents=True)
            (final / "adapter_config.json").write_text("{}")
            (final / "adapter_model.safetensors").write_bytes(b"fake")
            return {"total_steps": 2, "train_metrics_history": [{"loss": 2.0}, {"loss": 1.0}]}

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(manual_seed=lambda seed: None, use_deterministic_algorithms=lambda enabled: None),
    )
    monkeypatch.setitem(sys.modules, "gliner2", SimpleNamespace(GLiNER2=Model))
    monkeypatch.setitem(
        sys.modules, "gliner2.processor", SimpleNamespace(SamplingConfig=Sampling, SchemaTransformer=SimpleNamespace)
    )
    monkeypatch.setitem(
        sys.modules, "gliner2.training.data", SimpleNamespace(InputExample=SimpleNamespace, TrainingDataset=Dataset)
    )
    monkeypatch.setitem(
        sys.modules,
        "gliner2.training.trainer",
        SimpleNamespace(ExtractorTrainer=Trainer, TrainingConfig=SimpleNamespace),
    )
    report = pilot.run(base, train, output, max_steps=2)
    assert (
        report["training_query_policy"]
        == {
            "explicit": pilot.EXPLICIT_QUERY_POLICY,
            "legacy": pilot.TRAINING_QUERY_POLICY,
            "complete": pilot.COMPLETE_QUERY_POLICY,
        }[policy]
    )
    assert report["supervised_types"] == expected_queries
    assert report["per_record_query_counts"] == [
        {"id": "synthetic-1", "query_count": len(expected_queries), "selected_for_training": True}
    ]
    if policy == "complete":
        assert report["schema_role"] == "definitions_catalog"
        assert len(report["schema"]["schema"]) == 26
        assert report["target_schema"]["schema"] == list(SENSITIVE_DESCRIPTIONS)
        assert report["target_schema"]["schema_descriptions"] == SENSITIVE_DESCRIPTIONS
        assert "identical schema" in report["training_conditioning"]
        assert json.loads((output / "final" / "pii_guard_adapter.json").read_text()) == {
            "format_version": 1,
            "training_policy": pilot.COMPLETE_QUERY_POLICY,
            "required_composition": "dual-sensitive-v1",
            "target_schema_sha256": report["target_schema"]["schema_sha256"],
            "supervised_types": list(SENSITIVE_DESCRIPTIONS),
        }
        assert len(report["adapter_fingerprints_sha256"]["pii_guard_adapter.json"]) == 64
    else:
        assert "subsets" in report["training_conditioning"]
        assert not (output / "final" / "pii_guard_adapter.json").exists()
    assert report["optimizer_steps"] == 2
    assert report["loss_summary"]["mean"] == 1.5
    assert report["held_out_data_used"] is False
    assert len(report["adapter_fingerprints_sha256"]["adapter_model.safetensors"]) == 64
