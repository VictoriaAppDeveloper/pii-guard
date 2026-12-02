"""Context supervision remains balanced, exact and isolated from the prior corpus."""

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from pii_guard.benchmark_schema import SENSITIVE_DESCRIPTIONS, schema_definition, schema_metadata
from pii_guard.context_pilot_data import (
    DATASET_VERSION,
    NEGATIVE_TARGETS,
    SPLIT_SIZES,
    SUFFIXES,
    TOKEN_PATTERN,
    build_context_pilot_data,
    validate_context_pilot_data,
    write_context_pilot_data,
)
from pii_guard.evaluation import load_cases

ROOT = Path(__file__).resolve().parents[1]


def test_exact_balance_supervision_names_and_controls() -> None:
    data = build_context_pilot_data()
    validate_context_pilot_data(data, ROOT / "examples")
    types = list(schema_definition("sensitive-v1")[0])
    assert len(types) == 26
    for split, cases in data.items():
        assert len(cases) == SPLIT_SIZES[split]
        assert bool(cases[0]["pii"]) and not cases[1]["pii"]
        for lang in ("ru", "en", "pl"):
            local = [c for c in cases if c["lang"] == lang]
            groups = Counter(c["group"] for c in local)
            assert len(local) == (96 if split == "train" else 24)
            assert sum(bool(c["pii"]) for c in local) == len(local) // 2
            for raw in SENSITIVE_DESCRIPTIONS:
                assert groups[f"{raw}:positive"] == (6 if split == "train" else 2)
            for raw in ("person", "email"):
                assert groups[f"{raw}:positive"] == (12 if split == "train" else 2)
            for raw in ("disease", "treatment", "finance", "profession", "city", "code"):
                assert groups[f"{raw}:negative"] == (8 if split == "train" else 2)
        for case in cases:
            assert case["text"].endswith(SUFFIXES[case["lang"]])
            if split == "train":
                assert len(case["query_types"]) == 1
                if case["pii"]:
                    assert case["query_types"] == [case["pii"][0]["entity_type"]]
                else:
                    topic = case["group"].split(":")[0]
                    index = int(case["id"].rsplit("-", 1)[1])
                    assert case["query_types"] == [
                        NEGATIVE_TARGETS[topic] if index % 2 == 0 else "email" if topic == "city" else "person"
                    ]
            else:
                assert "query_types" not in case
            if case["pii"]:
                span = case["pii"][0]
                assert case["text"][span["start"] : span["end"]] == span["text"]
                assert len(TOKEN_PATTERN.findall(span["text"])) <= 8
                assert case["keep"]
                if span["entity_type"] == "person":
                    assert len(span["text"].split()) == 3
                if span["entity_type"] == "email":
                    assert span["text"].endswith("@example.org")
            else:
                assert case["keep"] == [case["text"]]


def test_reproducible_committed_files_and_manifest(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    manifest = write_context_pilot_data(first, ROOT / "examples")
    assert manifest == write_context_pilot_data(second, ROOT / "examples")
    assert manifest["schema"] == schema_metadata("sensitive-v1")
    assert manifest["synthetic_only"] is True
    stored = json.loads((first / "manifest.json").read_text())
    for filename in ("train.jsonl", "validation.jsonl", "test.jsonl", "manifest.json"):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()
        assert (first / filename).read_bytes() == (ROOT / "examples/train" / DATASET_VERSION / filename).read_bytes()
    for split in SPLIT_SIZES:
        payload = (first / f"{split}.jsonl").read_bytes()
        assert stored["splits"][split]["sha256"] == hashlib.sha256(payload).hexdigest()
        assert len(load_cases(first / f"{split}.jsonl")) == SPLIT_SIZES[split]


@pytest.mark.parametrize("problem", ["queries", "heldout_queries", "offset", "label", "keep", "width", "duplicate"])
def test_rejects_invalid_supervision_and_boundaries(problem: str) -> None:
    data = build_context_pilot_data()
    case = data["train"][0]
    if problem == "queries":
        case["query_types"] = ["person"]
    elif problem == "heldout_queries":
        data["test"][0]["query_types"] = ["medical_condition"]
    elif problem == "offset":
        case["pii"][0]["start"] += 1
    elif problem == "label":
        case["pii"][0]["label"] = "PERSON"
    elif problem == "keep":
        case["keep"] = [case["pii"][0]["text"]]
    elif problem == "width":
        text = "one two three four five six seven eight nine"
        case["text"] = text
        case["pii"][0]["text"] = text
        case["pii"][0]["start"] = 0
        case["pii"][0]["end"] = len(text)
    else:
        data["test"][0]["text"] = case["text"]
    with pytest.raises(ValueError):
        validate_context_pilot_data(data)


@pytest.mark.parametrize("overlap", ["text", "gold_prefix", "gold_suffix"])
def test_existing_files_are_read_only_leakage_checks(tmp_path: Path, overlap: str) -> None:
    data = build_context_pilot_data()
    original = copy.deepcopy(data)
    path = tmp_path / "eval" / "old.jsonl"
    path.parent.mkdir()
    case = data["train"][0]
    value = case["pii"][0]["text"]
    old: dict[str, object] = {"text": case["text"] if overlap == "text" else "unrelated", "pii": []}
    if overlap != "text":
        old["pii"] = [{"text": value[:12] if overlap == "gold_prefix" else "prefix " + value}]
    path.write_text(json.dumps(old))
    with pytest.raises(ValueError, match="overlap"):
        validate_context_pilot_data(data, tmp_path)
    assert data == original


def test_v2_changes_only_training_queries_and_preserves_historical_artifacts() -> None:
    historical_hashes = {
        "train": "16e84f5d05f515da1fd5a0a71d3eaa23b92579a5edd163bba6035cdeb99fc2f6",
        "validation": "a3ba036a7550bf5d2c2bf90bfb75f03afb0733dfebcad90aa0b3684c59eddb8d",
        "test": "4fcc41ba7be74c2a9fd5f45f3668de580e7e4424e4ef542a803178d37212ba25",
    }
    data = build_context_pilot_data()
    for split in SPLIT_SIZES:
        payload = (ROOT / "examples/train/context-v1" / f"{split}.jsonl").read_bytes()
        assert hashlib.sha256(payload).hexdigest() == historical_hashes[split]
        old = [json.loads(line) for line in payload.splitlines()]
        for previous, current in zip(old, data[split], strict=True):
            assert {k: v for k, v in previous.items() if k != "query_types"} == {
                k: v for k, v in current.items() if k != "query_types"
            }
        if split != "train":
            assert payload == (ROOT / "examples/train/context-v2" / f"{split}.jsonl").read_bytes()


def test_all_queried_types_have_positive_and_negative_supervision() -> None:
    cases = build_context_pilot_data()["train"]
    positive = {c["query_types"][0] for c in cases if c["pii"]}
    negative = {c["query_types"][0] for c in cases if not c["pii"]}
    assert positive == negative == set(SENSITIVE_DESCRIPTIONS) | {"person", "email"}
    assert all(len(c["query_types"]) == 1 for c in cases)


@pytest.mark.parametrize(
    ("relative_path", "allowed"),
    [
        ("train/repair-v1/train.jsonl", True),
        ("train/repair-v1/boundary/train.jsonl", True),
        ("train/repair-v1/boundary/validation.jsonl", False),
        ("train/repair-v1/boundary/test.jsonl", False),
        ("train/repair-v1/future/train.jsonl", False),
        ("train/repair-v1/validation.jsonl", False),
        ("train/repair-v1/test.jsonl", False),
        ("train/future-v1/train.jsonl", False),
        ("eval/repair-v1/train.jsonl", False),
    ],
)
def test_replay_exception_covers_only_repair_training(tmp_path: Path, relative_path: str, allowed: bool) -> None:
    data = build_context_pilot_data()
    case = data["train"][0]
    path = tmp_path / relative_path
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(case))
    if allowed:
        validate_context_pilot_data(data, tmp_path)
    else:
        with pytest.raises(ValueError, match="overlap"):
            validate_context_pilot_data(data, tmp_path)
