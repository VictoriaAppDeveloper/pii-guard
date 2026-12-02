"""Prepare a small deterministic, fully synthetic training pilot without model imports."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import TypedDict

from pii_guard.benchmark_schema import schema_definition, schema_metadata
from pii_guard.pilot_templates import FRAMES, NAMES, PAIRS, PUBLIC

SPLIT_SIZES = {"train": 144, "validation": 72, "test": 72}
LANGUAGES = ("ru", "en", "pl")


class PilotSpan(TypedDict):
    """An exact half-open annotation, including its frozen raw schema type."""

    label: str
    entity_type: str
    text: str
    start: int
    end: int


class PilotCase(TypedDict):
    """An evaluation-compatible synthetic training case."""

    id: str
    lang: str
    group: str
    text: str
    pii: list[PilotSpan]
    keep: list[str]


def _case(split: str, lang: str, group: str, index: int, text: str, fragment: str = "") -> PilotCase:
    entity_type = group.split(":")[0]
    label_map, _ = schema_definition("sensitive-v1")
    spans: list[PilotSpan] = []
    if fragment:
        start = text.index(fragment)
        spans.append(
            {
                "label": label_map[entity_type].value,
                "entity_type": entity_type,
                "text": fragment,
                "start": start,
                "end": start + len(fragment),
            }
        )
    return {
        "id": f"pilot-v1-{split}-{lang}-{group.replace(':', '-')}-{index:02d}",
        "lang": lang,
        "group": group,
        "text": text,
        "pii": spans,
        "keep": [] if spans else [text],
    }


def build_pilot_data() -> dict[str, list[PilotCase]]:
    """Build authored pairs and controls in a fixed order; never read regression examples."""
    result: dict[str, list[PilotCase]] = {}
    for split in SPLIT_SIZES:
        cases: list[PilotCase] = []
        for lang in LANGUAGES:
            personal_frame, identity_frame, public_frame = FRAMES[split][lang]
            for category, pairs in PAIRS[split][lang].items():
                for index, (personal, generic) in enumerate(pairs):
                    cases.append(
                        _case(split, lang, f"{category}:positive", index, personal_frame.format(personal), personal)
                    )
                    cases.append(_case(split, lang, f"{category}:negative", index, public_frame.format(generic)))
            for index, name in enumerate(NAMES[split]):
                cases.append(_case(split, lang, "person:positive", index, identity_frame.format(name), name))
                email = f"{split[:2]}{lang}{index}@example.org"
                cases.append(_case(split, lang, "email:positive", index, identity_frame.format(email), email))
            for index, term in enumerate(PUBLIC[split]):
                cases.append(_case(split, lang, "public:negative", index, public_frame.format(term)))
        result[split] = cases
    validate_pilot_data(result)
    return result


def _positions(text: str, fragment: str) -> list[tuple[int, int]]:
    return [(match.start(), match.start() + len(fragment)) for match in re.finditer(f"(?={re.escape(fragment)})", text)]


def validate_pilot_data(data: dict[str, list[PilotCase]], regression_dir: Path | None = None) -> None:
    """Reject malformed spans, undeclared negatives, duplicates and exact regression leakage."""
    if set(data) != set(SPLIT_SIZES):
        raise ValueError("unexpected pilot splits")
    label_map, _ = schema_definition("sensitive-v1")
    ids: set[str] = set()
    texts: set[str] = set()
    for split, cases in data.items():
        if len(cases) != SPLIT_SIZES[split]:
            raise ValueError(f"wrong size for {split}")
        if Counter(case["lang"] for case in cases) != dict.fromkeys(LANGUAGES, len(cases) // 3):
            raise ValueError(f"wrong language balance for {split}")
        for case in cases:
            text = case["text"]
            if not text.strip() or case["id"] in ids or text in texts:
                raise ValueError("empty text or duplicate id/text")
            ids.add(case["id"])
            texts.add(text)
            spans = case["pii"]
            if not spans and case["keep"] != [text]:
                raise ValueError("negative must explicitly preserve its complete text")
            if bool(spans) != case["group"].endswith(":positive"):
                raise ValueError("group polarity disagrees with annotations")
            occupied: set[int] = set()
            for span in spans:
                raw_type = span["entity_type"]
                start, end, fragment = span["start"], span["end"], span["text"]
                if raw_type not in label_map or span["label"] != label_map[raw_type].value:
                    raise ValueError("annotation outside frozen schema")
                if (
                    type(start) is not int
                    or type(end) is not int
                    or not 0 <= start < end <= len(text)
                    or text[start:end] != fragment
                    or not fragment.strip()
                    or len(fragment.split()) > 8
                ):
                    raise ValueError("invalid annotation offsets or width")
                positions = set(range(start, end))
                if occupied & positions:
                    raise ValueError("overlapping annotations")
                occupied.update(positions)
                declared = {(s["start"], s["end"]) for s in spans if s["text"] == fragment}
                if set(_positions(text, fragment)) != declared:
                    raise ValueError("unannotated repeated positive fragment")
            for fragment in case["keep"]:
                if not fragment.strip() or fragment not in text:
                    raise ValueError("invalid keep fragment")
                for start, end in _positions(text, fragment):
                    if occupied.intersection(range(start, end)):
                        raise ValueError("pii/keep overlap")
    if regression_dir is not None:
        for path in sorted(regression_dir.glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip() and json.loads(line)["text"] in texts:
                    raise ValueError(f"exact regression text copied from {path.name}")


def _encode(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def write_pilot_data(output: Path, regression_dir: Path) -> dict[str, object]:
    """Validate and write reproducible JSONL files plus their provenance manifest."""
    data = build_pilot_data()
    validate_pilot_data(data, regression_dir)
    metadata = schema_metadata("sensitive-v1")
    splits: dict[str, object] = {}
    output.mkdir(parents=True, exist_ok=True)
    for split, cases in data.items():
        payload = b"".join(_encode(case) + b"\n" for case in cases)
        (output / f"{split}.jsonl").write_bytes(payload)
        splits[split] = {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "count": len(cases),
            "languages": dict(Counter(case["lang"] for case in cases)),
            "categories": dict(sorted(Counter(case["group"] for case in cases).items())),
        }
    manifest: dict[str, object] = {
        "dataset": "pilot-v1",
        "synthetic_only": True,
        "schema": metadata,
        "schema_metadata_sha256": hashlib.sha256(_encode(metadata)).hexdigest(),
        "method": "Deterministic human-authored tables; fixed iteration order; no random seed or external generator.",
        "split_design": "Separate vocabulary and framing per split; translated concepts stay in one split. "
        "Personal/generic contrast pairs stay together. Fictional roles/names and example.org email controls only. "
        "Public cities, technologies and code terms are negative controls. No eval corpus is a training source.",
        "regression_check": "Exact text comparison against examples/eval/*.jsonl; read only for leakage validation.",
        "limitations": "Small template-based pilot; held-out vocabulary does not establish real-world generalization.",
        "splits": splits,
    }
    (output / "manifest.json").write_bytes(json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8") + b"\n")
    return manifest
