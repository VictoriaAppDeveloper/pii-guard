"""Repair supervision preserves core annotations and isolates new held-out examples."""

import copy
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import pytest

from pii_guard.benchmark_schema import SENSITIVE_DESCRIPTIONS, schema_metadata
from pii_guard.evaluation import load_cases
from pii_guard.repair_pilot_data import (
    DATASET_VERSION,
    PROVENANCE_CORPORA,
    SPLIT_SIZES,
    SUPERVISION_POLICY,
    build_repair_pilot_data,
    validate_repair_pilot_data,
    write_repair_pilot_data,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def test_fixed_complete_supervision_balance_and_source_selection() -> None:
    data = build_repair_pilot_data(EXAMPLES)
    train = data["train"]
    source = {
        c["id"]: c
        for name in ("pilot-v1", "context-v2")
        for c in (json.loads(line) for line in (EXAMPLES / "train" / name / "train.jsonl").read_text().splitlines())
    }
    assert len(train) == 240
    assert sum(any(s["entity_type"] in SENSITIVE_DESCRIPTIONS for s in c["pii"]) for c in train) == 120
    assert sum(bool(c["pii"]) for c in train) == 156
    assert sum(c["group"] == "medical_treatment:positive" for c in train) == 30
    for case in train:
        assert case["query_types"] == list(SENSITIVE_DESCRIPTIONS)
        assert case["supervision_policy"] == SUPERVISION_POLICY
        if case["id"] in source:
            assert case["text"] == source[case["id"]]["text"]
        if case["group"] == "medical_treatment:positive":
            assert len(case["pii"]) == 2
            treatment, condition = case["pii"]
            assert treatment["entity_type"] == "medical_treatment"
            assert condition == {**treatment, "entity_type": "medical_condition"}
    for lang in ("ru", "en", "pl"):
        local = [c for c in train if c["lang"] == lang]
        assert len(local) == 80
        assert sum(any(s["entity_type"] in SENSITIVE_DESCRIPTIONS for s in c["pii"]) for c in local) == 40
        assert Counter(c["group"] for c in local)["person:positive"] == 4
        assert Counter(c["group"] for c in local)["email:positive"] == 4
        secrets = [s for c in local for s in c["pii"] if s["label"] == "SECRET"]
        assert Counter(s["entity_type"] for s in secrets) == {"password": 2, "api_key": 1, "access_token": 1}
    for split in ("validation", "test"):
        for lang in ("ru", "en", "pl"):
            local = [c for c in data[split] if c["lang"] == lang]
            assert len(local) == 24
            assert sum(bool(c["pii"]) for c in local) == 12
            groups = Counter(c["group"] for c in local)
            for raw in SENSITIVE_DESCRIPTIONS:
                assert groups[f"{raw}:positive"] == 2
            assert groups["person:positive"] == 2
            assert groups["password:positive"] == groups["api_key:positive"] == 1
            assert all("query_types" not in c and "supervision_policy" not in c for c in local)


def test_reproducible_artifacts_and_frozen_sources(tmp_path: Path) -> None:
    committed = EXAMPLES / "train" / DATASET_VERSION
    manifest = write_repair_pilot_data(tmp_path, EXAMPLES)
    assert manifest["schema"] == schema_metadata("sensitive-v1")
    for filename in ("manifest.json", "train.jsonl", "validation.jsonl", "test.jsonl"):
        assert (tmp_path / filename).read_bytes() == (committed / filename).read_bytes()
    for split, count in SPLIT_SIZES.items():
        assert len(load_cases(tmp_path / f"{split}.jsonl")) == count
    stored = json.loads((committed / "manifest.json").read_text())
    for name, digest in stored["source_sha256"].items():
        assert hashlib.sha256((EXAMPLES / name).read_bytes()).hexdigest() == digest


def test_future_corpus_preserves_provenance_but_is_still_checked_for_leakage(tmp_path: Path) -> None:
    examples = tmp_path / "examples"
    for name in PROVENANCE_CORPORA:
        target = examples / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(EXAMPLES / name, target)
    future = examples / "eval/future.jsonl"
    future.write_text(json.dumps({"text": "A neutral synthetic future corpus row.", "pii": []}) + "\n")
    output = tmp_path / "generated"
    write_repair_pilot_data(output, examples)
    for filename in ("manifest.json", "train.jsonl", "validation.jsonl", "test.jsonl"):
        assert (output / filename).read_bytes() == (EXAMPLES / "train" / DATASET_VERSION / filename).read_bytes()
    data = build_repair_pilot_data(examples)
    future.write_text(json.dumps({"text": data["test"][0]["text"], "pii": []}) + "\n")
    with pytest.raises(ValueError, match="held-out text overlap"):
        validate_repair_pilot_data(data, examples)


@pytest.mark.parametrize("problem", ["queries", "policy", "heldout", "offset", "label", "keep", "width", "duplicate"])
def test_invalid_rows_are_rejected(problem: str) -> None:
    data = build_repair_pilot_data(EXAMPLES)
    case = data["train"][0]
    if problem == "queries":
        case["query_types"] = ["medical_condition"]
    elif problem == "policy":
        del case["supervision_policy"]
    elif problem == "heldout":
        data["test"][0]["query_types"] = list(SENSITIVE_DESCRIPTIONS)
    elif problem == "offset":
        case["pii"][0]["start"] += 1
    elif problem == "label":
        case["pii"][0]["label"] = "PERSON"
    elif problem == "keep":
        case["keep"] = [case["pii"][0]["text"]]
    elif problem == "width":
        value = "one two three four five six seven eight nine"
        case["text"] = value
        case["keep"] = []
        case["pii"][0].update({"text": value, "start": 0, "end": len(value)})
    else:
        data["test"][0]["text"] = case["text"]
    with pytest.raises(ValueError):
        validate_repair_pilot_data(data)


@pytest.mark.parametrize("problem", ["text", "gold_in_text", "gold_reused"])
def test_old_artifacts_are_leakage_checks_only(tmp_path: Path, problem: str) -> None:
    data = build_repair_pilot_data(EXAMPLES)
    original = copy.deepcopy(data)
    fresh = data["validation"][0]
    value = fresh["pii"][0]["text"]
    old = {
        "text": fresh["text"]
        if problem == "text"
        else "Archived " + value
        if problem == "gold_in_text"
        else "unrelated",
        "pii": [{"text": value}] if problem == "gold_reused" else [],
    }
    (tmp_path / "archive.jsonl").write_text(json.dumps(old))
    with pytest.raises(ValueError, match=r"overlap|old text|reused"):
        validate_repair_pilot_data(data, tmp_path)
    assert data == original


def test_missing_treatment_condition_is_rejected() -> None:
    data = build_repair_pilot_data(EXAMPLES)
    case = next(c for c in data["train"] if c["group"] == "medical_treatment:positive")
    case["pii"] = [case["pii"][0]]
    with pytest.raises(ValueError, match="complete condition supervision"):
        validate_repair_pilot_data(data)
