"""The pilot must remain small, reproducible, fully declared and isolated from eval."""

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from pii_guard.benchmark_schema import SENSITIVE_DESCRIPTIONS, schema_metadata
from pii_guard.evaluation import load_cases
from pii_guard.pilot_data import SPLIT_SIZES, build_pilot_data, validate_pilot_data, write_pilot_data
from pii_guard.pilot_templates import NAMES, PAIRS, PUBLIC

ROOT = Path(__file__).resolve().parents[1]


def test_balance_schema_width_and_contrast_pairs() -> None:
    data = build_pilot_data()
    validate_pilot_data(data, ROOT / "examples/eval")
    for split, cases in data.items():
        assert len(cases) == SPLIT_SIZES[split]
        assert Counter(case["lang"] for case in cases) == dict.fromkeys(("ru", "en", "pl"), len(cases) // 3)
        assert sum(bool(case["pii"]) for case in cases) == len(cases) // 2
        for lang in ("ru", "en", "pl"):
            sensitive = [c for c in cases if c["lang"] == lang and c["group"].split(":")[0] in SENSITIVE_DESCRIPTIONS]
            assert len(sensitive) == (32 if split == "train" else 16)
            for positive, negative in zip(sensitive[::2], sensitive[1::2], strict=True):
                assert positive["pii"][0]["label"] == "OTHER"
                assert negative["pii"] == []
                assert negative["keep"] == [negative["text"]]
        for case in cases:
            for span in case["pii"]:
                assert len(span["text"].split()) <= 8
                assert case["text"][span["start"] : span["end"]] == span["text"]
                if span["entity_type"] == "email":
                    assert span["text"].endswith("@example.org")


def test_authored_lexical_tables_and_controls_are_split_disjoint() -> None:
    seen: set[str] = set()
    for split in SPLIT_SIZES:
        values = {
            value
            for categories in PAIRS[split].values()
            for pairs in categories.values()
            for pair in pairs
            for value in pair
        }
        values.update(NAMES[split])
        values.update(PUBLIC[split])
        values.update(span["text"] for case in build_pilot_data()[split] for span in case["pii"])
        assert seen.isdisjoint(values)
        seen.update(values)


def test_reproducibility_manifest_and_committed_artifacts(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    manifest = write_pilot_data(first, ROOT / "examples/eval")
    assert manifest == write_pilot_data(second, ROOT / "examples/eval")
    assert manifest["synthetic_only"] is True
    assert manifest["schema"] == schema_metadata("sensitive-v1")
    for filename in ("train.jsonl", "validation.jsonl", "test.jsonl", "manifest.json"):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()
        assert (first / filename).read_bytes() == (ROOT / "examples/train/pilot-v1" / filename).read_bytes()
    stored = json.loads((first / "manifest.json").read_text())
    for split in SPLIT_SIZES:
        payload = (first / f"{split}.jsonl").read_bytes()
        assert stored["splits"][split]["sha256"] == hashlib.sha256(payload).hexdigest()
        assert len(load_cases(first / f"{split}.jsonl")) == SPLIT_SIZES[split]


@pytest.mark.parametrize("problem", ["offset", "width", "label", "raw_type", "keep", "negative", "id", "text"])
def test_validation_rejects_corruption(problem: str) -> None:
    data = build_pilot_data()
    case = data["train"][0]
    if problem == "offset":
        case["pii"][0]["start"] += 1
    elif problem == "width":
        case["text"] = "one two three four five six seven eight nine"
        case["pii"][0]["text"] = case["text"]
        case["pii"][0]["start"] = 0
        case["pii"][0]["end"] = len(case["text"])
    elif problem == "label":
        case["pii"][0]["label"] = "PERSON"
    elif problem == "raw_type":
        case["pii"][0]["entity_type"] = "not_in_schema"
    elif problem == "keep":
        case["keep"] = [case["pii"][0]["text"]]
    elif problem == "negative":
        data["train"][1]["keep"] = []
    elif problem == "id":
        data["test"][0]["id"] = case["id"]
    else:
        data["test"][0]["text"] = case["text"]
    with pytest.raises(ValueError):
        validate_pilot_data(data)


def test_all_repeated_positive_occurrences_require_offsets() -> None:
    data = build_pilot_data()
    case = data["test"][48]  # Includes Polish diacritics; offsets are Unicode character positions.
    span = case["pii"][0]
    case["text"] += " " + span["text"]
    with pytest.raises(ValueError, match="repeated"):
        validate_pilot_data(data)
    repeated = copy.copy(span)
    repeated["start"] = len(case["text"]) - len(span["text"])
    repeated["end"] = len(case["text"])
    case["pii"].append(repeated)
    validate_pilot_data(data)


def test_regression_file_can_only_be_a_leakage_check(tmp_path: Path) -> None:
    data = build_pilot_data()
    original = copy.deepcopy(data)
    (tmp_path / "regression.jsonl").write_text(json.dumps({"text": data["validation"][0]["text"]}) + "\n")
    with pytest.raises(ValueError, match="regression text"):
        validate_pilot_data(data, tmp_path)
    assert data == original
