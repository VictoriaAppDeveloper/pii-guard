"""Boundary training keeps replay bytes intact and excludes personal cues from gold."""

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from pii_guard.benchmark_schema import SENSITIVE_DESCRIPTIONS
from pii_guard.context_pilot_data import TOKEN_PATTERN
from pii_guard.repair_boundary_data import (
    ORIGINAL_TRAIN_SHA256,
    ROLE,
    build_repair_boundary_data,
    validate_repair_boundary_data,
    write_repair_boundary_data,
)
from pii_guard.repair_pilot_data import SUPERVISION_POLICY

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
OUTPUT = EXAMPLES / "train/repair-v1/boundary"


def test_balanced_eight_token_boundary_supervision() -> None:
    rows = build_repair_boundary_data(EXAMPLES)
    assert len(rows) == 312
    assert Counter(c["lang"] for c in rows) == {"ru": 104, "en": 104, "pl": 104}
    assert sum(any(s["entity_type"] in SENSITIVE_DESCRIPTIONS for s in c["pii"]) for c in rows) == 156
    for lang in ("ru", "en", "pl"):
        additions = [c for c in rows[240:] if c["lang"] == lang]
        assert len(additions) == 24
        assert sum(bool(c["pii"]) for c in additions) == 12
        for case in additions:
            assert case["query_types"] == list(SENSITIVE_DESCRIPTIONS)
            assert case["supervision_policy"] == SUPERVISION_POLICY
            if not case["pii"]:
                assert case["keep"] == [case["text"]]
                continue
            span = case["pii"][0]
            assert span["entity_type"] == ROLE
            assert span["label"] == "OTHER"
            assert len(TOKEN_PATTERN.findall(span["text"])) == 8
            assert span["start"] > 0
            assert case["text"][span["start"] : span["end"]] == span["text"]
            assert case["text"][: span["start"]].strip() in case["keep"]
            assert not span["text"].startswith(("я ", "I ", "Jestem ", "Pracuję "))


def test_replay_and_committed_files_are_byte_exact(tmp_path: Path) -> None:
    original = EXAMPLES / "train/repair-v1/train.jsonl"
    payload = original.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == ORIGINAL_TRAIN_SHA256
    manifest = write_repair_boundary_data(tmp_path, EXAMPLES)
    for filename in ("train.jsonl", "manifest.json"):
        assert (tmp_path / filename).read_bytes() == (OUTPUT / filename).read_bytes()
    assert (tmp_path / "train.jsonl").read_bytes().startswith(payload)
    assert set(p.name for p in tmp_path.iterdir()) == {"train.jsonl", "manifest.json"}
    assert manifest["target_positive"] == manifest["target_negative"] == 156
    assert manifest["augmentation_gold_token_counts"] == {8: 36}
    for split in ("validation", "test"):
        expected = json.loads((EXAMPLES / "train/repair-v1/manifest.json").read_text())["splits"][split]["sha256"]
        assert hashlib.sha256((original.parent / f"{split}.jsonl").read_bytes()).hexdigest() == expected


@pytest.mark.parametrize("problem", ["replay", "queries", "policy", "offset", "width", "cue", "keep", "polarity"])
def test_invalid_training_is_rejected(problem: str) -> None:
    rows = build_repair_boundary_data(EXAMPLES)
    positive, negative = rows[240:242]
    if problem == "replay":
        rows[0]["text"] += " changed"
    elif problem == "queries":
        positive["query_types"] = [ROLE]
    elif problem == "policy":
        del positive["supervision_policy"]
    elif problem == "offset":
        positive["pii"][0]["start"] += 1
    elif problem == "width":
        span = positive["pii"][0]
        span["text"] = "extra " + span["text"]
        positive["text"] = positive["text"][: span["start"]] + span["text"] + "."
        span["end"] += 6
    elif problem == "cue":
        span = positive["pii"][0]
        positive["text"] = span["text"] + "."
        span["start"], span["end"] = 0, len(span["text"])
    elif problem == "keep":
        positive["keep"] = [positive["pii"][0]["text"]]
    else:
        negative["keep"] = []
    with pytest.raises(ValueError):
        validate_repair_boundary_data(rows, EXAMPLES)


def test_new_rows_reject_existing_text_or_gold_without_mutation(tmp_path: Path) -> None:
    # Local source bytes are copied solely to exercise the validator's exact lineage contract.
    source = tmp_path / "train/repair-v1/train.jsonl"
    source.parent.mkdir(parents=True)
    source.write_bytes((EXAMPLES / "train/repair-v1/train.jsonl").read_bytes())
    rows = build_repair_boundary_data(EXAMPLES)
    before = copy.deepcopy(rows)
    (tmp_path / "eval").mkdir()
    value = rows[240]["pii"][0]["text"]
    (tmp_path / "eval/prior.jsonl").write_text(json.dumps({"text": "Archived " + value, "pii": []}))
    with pytest.raises(ValueError, match="overlaps existing corpus"):
        validate_repair_boundary_data(rows, tmp_path)
    assert rows == before


def test_original_plain_augmentation_and_added_boundary_classes() -> None:
    rows = build_repair_boundary_data(EXAMPLES)
    payload = b"".join((EXAMPLES / "train/repair-v1/boundary/train.jsonl").read_bytes().splitlines(keepends=True)[:288])
    assert hashlib.sha256(payload).hexdigest() == "7161fce7d3afa2c285e2e6fffcedfe46cdfabaa73dd6466c6325a07695af386b"
    for lang in ("ru", "en", "pl"):
        positives = [c for c in rows[288:] if c["lang"] == lang and c["pii"]]
        assert len(positives) == 4
        assert sum("«" in c["pii"][0]["text"] for c in positives) == 2
        for case in positives[2:]:
            span = case["pii"][0]
            assert span["text"].endswith("»")
            assert len(span["text"].split()) == 6
            assert case["text"][span["end"] - 1] == "»"
