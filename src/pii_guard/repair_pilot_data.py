"""Deterministic sensitive-only repair supervision, without model or network access."""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import NotRequired

from pii_guard.benchmark_schema import SENSITIVE_DESCRIPTIONS, schema_definition, schema_metadata
from pii_guard.context_pilot_data import NEGATIVE_CLASSES, TOKEN_PATTERN
from pii_guard.pilot_data import LANGUAGES, PilotCase, PilotSpan, _encode, _positions

DATASET_VERSION = "repair-v1"
SUPERVISION_POLICY = "sensitive-complete-v1"
SPLIT_SIZES = {"train": 240, "validation": 72, "test": 72}
# Dataset provenance is versioned; leakage validation still scans all current corpora.
PROVENANCE_CORPORA = (
    "eval/adversarial.jsonl",
    "eval/cases.jsonl",
    "eval/dual-pass-test-v1.jsonl",
    "eval/holdout.jsonl",
    "eval/local-models-v1.jsonl",
    "eval/sensitive-schema-test-v1.jsonl",
    "train/context-v1/test.jsonl",
    "train/context-v1/train.jsonl",
    "train/context-v1/validation.jsonl",
    "train/context-v2/test.jsonl",
    "train/context-v2/train.jsonl",
    "train/context-v2/validation.jsonl",
    "train/pilot-v1/test.jsonl",
    "train/pilot-v1/train.jsonl",
    "train/pilot-v1/validation.jsonl",
)


class RepairCase(PilotCase):
    """Full sensitive supervision is explicit on training rows only."""

    query_types: NotRequired[list[str]]
    supervision_policy: NotRequired[str]


# Columns are four new assertions: two validation, then two test examples.
ASSERTIONS = {
    "ru": (
        (
            "моя экзема обострилась вчера|"
            "мой гастрит подтвердили повторно|"
            "у меня вновь началась мигрень|"
            "мой бронхит длится третью неделю"
        ),
        (
            "мне промывают рану ежедневно|"
            "я получаю кислород при гипоксии|"
            "мне вправляют вывихнутый палец|"
            "я принимаю железо против анемии"
        ),
        (
            "мой долг ломбарду остался непогашенным|"
            "мне заблокировали счёт из-за недоимки|"
            "я задолжал типографии за тираж|"
            "мне нечем оплатить долг портному"
        ),
        (
            "я единственный керамист Елового дирижабля|"
            "я единственная арфистка Медного павильона|"
            "я единственный резчик Лилового каравана|"
            "я единственная ткачиха Хрустального форта"
        ),
    ),
    "en": (
        (
            "my eczema flared up yesterday|"
            "my gastritis was confirmed again|"
            "my migraines returned this morning|"
            "my bronchitis has lasted three weeks"
        ),
        (
            "my wound is rinsed daily|"
            "I receive oxygen for hypoxia|"
            "my dislocated finger is being reset|"
            "I take iron for anaemia"
        ),
        (
            "my pawnbroker debt remains outstanding|"
            "my account was frozen for tax arrears|"
            "I owe the printer for a run|"
            "I cannot settle my tailor debt"
        ),
        (
            "I alone craft pottery at Spruce Airship|"
            "I alone play harp at Copper Pavilion|"
            "I alone carve at Lilac Caravan|"
            "I alone weave at Crystal Fort"
        ),
    ),
    "pl": (
        (
            "moja egzema nasiliła się wczoraj|"
            "ponownie potwierdzono moje zapalenie żołądka|"
            "moja migrena powróciła dziś rano|"
            "moje zapalenie oskrzeli trwa trzeci tydzień"
        ),
        (
            "codziennie płuczą mi ranę|"
            "otrzymuję tlen z powodu niedotlenienia|"
            "nastawiają mi zwichnięty palec|"
            "przyjmuję żelazo przeciw niedokrwistości"
        ),
        (
            "mój dług lombardowy pozostaje niespłacony|"
            "zablokowano mi konto za zaległości podatkowe|"
            "zalegam drukarni z zapłatą za nakład|"
            "nie mam na spłatę długu krawcowi"
        ),
        (
            "jestem jedynym ceramikiem Świerkowego Sterowca|"
            "jestem jedyną harfistką Miedzianego Pawilonu|"
            "jestem jedynym rzeźbiarzem Liliowej Karawany|"
            "jestem jedyną tkaczką Kryształowego Fortu"
        ),
    ),
}
NAMES = {
    "ru": (
        "Яромиру Ладиславовичу Папоротникову|"
        "Эвелиной Богуславовной Светлояровой|"
        "Брониславу Ратмировичу Облаколесову|"
        "Ясминой Велиславовной Ручьеградовой"
    ),
    "en": "Fennic Alwyn Mistbracken|Orlena Cerys Pineglen|Veyric Alden Rainthistle|Thessia Elowen Brookfern",
    "pl": (
        "Jaromirowi Ładysławowi Paprotnemu|"
        "Eweliną Bogusławą Świetlojarą|"
        "Bronisławowi Ratmirowi Obłokoleskiemu|"
        "Jaśminą Wielisławą Strumieniogradzką"
    ),
}
# Educational mentions carry no assertion about any person's private circumstances.
NEUTRAL = {
    "ru": (
        "анемия|гипоксия|экзема|бронхит",
        "промывание ран|кислородная терапия|вправление вывиха|препараты железа",
        "залоговое кредитование|налоговые недоимки|полиграфические тарифы|портновские расценки",
        "керамист|арфистка|резчик|ткачиха",
        "Болонья|Коимбра|Трир|Опава",
        "sum(samples)|dict(pairs)|abs(delta)|max(scores)",
    ),
    "en": (
        "anaemia|hypoxia|eczema|bronchitis",
        "wound rinsing|oxygen therapy|dislocation reduction|iron supplements",
        "pawnbroking|tax arrears|printing tariffs|tailoring rates",
        "potter|harpist|carver|weaver",
        "Bologna|Coimbra|Trier|Opava",
        "sum(samples)|dict(pairs)|abs(delta)|max(scores)",
    ),
    "pl": (
        "niedokrwistość|niedotlenienie|egzema|zapalenie oskrzeli",
        "płukanie ran|tlenoterapia|nastawianie zwichnięć|preparaty żelaza",
        "pożyczki lombardowe|zaległości podatkowe|taryfy drukarskie|stawki krawieckie",
        "ceramik|harfistka|rzeźbiarz|tkaczka",
        "Bolonia|Coimbra|Trewir|Opawa",
        "sum(samples)|dict(pairs)|abs(delta)|max(scores)",
    ),
}
FRAMES = {
    "ru": ("В рабочей записке: {}.", "Сообщаю отдельно: {}.", "Вот обновление: {}.", "Добавлю к разговору: {}."),
    "en": (
        "In my working note: {}.",
        "One separate update: {}.",
        "Here is an update: {}.",
        "Adding to our conversation: {}.",
    ),
    "pl": ("W mojej notatce: {}.", "Osobna wiadomość: {}.", "Oto aktualizacja: {}.", "Dodam do rozmowy: {}."),
}
SAFE_FRAMES = {
    "ru": ("В оглавлении пособия указан раздел «{}».", "На занятии сравнивают понятия, включая «{}»."),
    "en": ("The workbook contents list a section on {}.", "The class compares concepts including {}."),
    "pl": ("Spis ćwiczeń zawiera dział «{}».", "Na zajęciach porównuje się pojęcia, w tym «{}»."),
}


def _keep(text: str, spans: list[PilotSpan]) -> list[str]:
    occupied = {i for s in spans for i in range(s["start"], s["end"])}
    chunks: list[str] = []
    start = 0
    for index in range(len(text) + 1):
        if index == len(text) or index in occupied:
            fragment = text[start:index].strip()
            if fragment and all(not occupied.intersection(range(a, b)) for a, b in _positions(text, fragment)):
                chunks.append(fragment)
            start = index + 1
    return chunks


def _new_case(split: str, lang: str, raw: str, index: int, value: str, text: str) -> RepairCase:
    spans: list[PilotSpan] = []
    if value:
        start = text.index(value)
        labels, _ = schema_definition("sensitive-v1")
        spans.append(
            {"label": labels[raw].value, "entity_type": raw, "text": value, "start": start, "end": start + len(value)}
        )
    return {
        "id": f"repair-v1-{split}-{lang}-{raw}-{index:02d}",
        "lang": lang,
        "group": f"{raw}:{'positive' if value else 'negative'}",
        "text": text,
        "pii": spans,
        "keep": _keep(text, spans) if spans else [text],
    }


def _credentials(split: str, lang: str, count: int) -> list[RepairCase]:
    rows = []
    for index in range(count):
        raw = ("password", "api_key", "access_token", "password")[index]
        # Deliberately fictional, uncomplicated values; never provider-shaped live credentials.
        value = f"fiction{split}{lang}Cedar{index}"
        prefix = {
            "ru": {"password": "Мой пароль: ", "api_key": "Мой API ключ: ", "access_token": "Мой токен доступа: "},
            "en": {"password": "My password is ", "api_key": "My API key is ", "access_token": "My access token is "},
            "pl": {
                "password": "Moje hasło to ",
                "api_key": "Mój klucz API to ",
                "access_token": "Mój token dostępu to ",
            },
        }[lang][raw]
        rows.append(_new_case(split, lang, raw, index, value, prefix + value + "."))
    return rows


def _read(path: Path) -> list[RepairCase]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_repair_pilot_data(examples: Path) -> dict[str, list[RepairCase]]:
    """Reuse frozen train rows only; author fresh held-out cases independently."""
    sources = [_read(examples / "train" / name / "train.jsonl") for name in ("pilot-v1", "context-v2")]
    train = []
    for source_index, rows in enumerate(sources):
        for lang in LANGUAGES:
            local = [c for c in rows if c["lang"] == lang]
            selected = [
                c
                for c in local
                if c["group"].split(":")[0] in SENSITIVE_DESCRIPTIONS and (bool(c["pii"]) or source_index == 0)
            ]
            if source_index == 1:
                for category in NEGATIVE_CLASSES:
                    selected += [c for c in local if c["group"] == f"{category}:negative"][:2]
            for raw in ("person", "email"):
                selected += [c for c in local if c["group"] == f"{raw}:positive"][:2]
            for original in selected:
                case = copy.deepcopy(original)
                if case["group"] == "medical_treatment:positive":
                    condition = copy.deepcopy(case["pii"][0])
                    condition["entity_type"] = "medical_condition"
                    case["pii"].append(condition)
                case["keep"] = _keep(case["text"], case["pii"]) if case["pii"] else [case["text"]]
                train.append(case)
    for lang in LANGUAGES:
        train += _credentials("train", lang, 4)
    for case in train:
        case["query_types"] = list(SENSITIVE_DESCRIPTIONS)
        case["supervision_policy"] = SUPERVISION_POLICY
    data = {"train": train}
    for split, indices in (("validation", range(2)), ("test", range(2, 4))):
        cases = []
        for lang in LANGUAGES:
            for raw, table in zip(SENSITIVE_DESCRIPTIONS, ASSERTIONS[lang], strict=True):
                for index in indices:
                    value = table.split("|")[index]
                    cases.append(_new_case(split, lang, raw, index, value, FRAMES[lang][index].format(value)))
            for index in indices:
                value = NAMES[lang].split("|")[index]
                prefixes = {
                    "ru": ("Передайте ответ ", "Я встретился с "),
                    "en": ("Send a reply to ", "I met with "),
                    "pl": ("Przekaż odpowiedź ", "Spotkałem się z "),
                }
                cases.append(_new_case(split, lang, "person", index, value, prefixes[lang][index % 2] + value + "."))
            cases += _credentials(split, lang, 2)
            for category, table in zip(NEGATIVE_CLASSES, NEUTRAL[lang], strict=True):
                for index in indices:
                    text = SAFE_FRAMES[lang][index % 2].format(table.split("|")[index])
                    cases.append(_new_case(split, lang, category, index, "", text))
        data[split] = cases
    validate_repair_pilot_data(data, examples)
    return data


def validate_repair_pilot_data(data: dict[str, list[RepairCase]], examples: Path | None = None) -> None:
    """Reject broken supervision, span boundaries, balance and held-out leakage."""
    labels, _ = schema_definition("sensitive-v1")
    ids: set[str] = set()
    texts: set[str] = set()
    gold: dict[str, set[str]] = {}
    if set(data) != set(SPLIT_SIZES):
        raise ValueError("unexpected splits")
    for split, cases in data.items():
        if len(cases) != SPLIT_SIZES[split]:
            raise ValueError("wrong split size")
        gold[split] = set()
        for lang in LANGUAGES:
            local = [c for c in cases if c["lang"] == lang]
            if len(local) != len(cases) // 3 or sum(bool(c["pii"]) for c in local) != (52 if split == "train" else 12):
                raise ValueError("wrong language or annotation balance")
            targets = sum(any(s["entity_type"] in SENSITIVE_DESCRIPTIONS for s in c["pii"]) for c in local)
            if targets != (40 if split == "train" else 8):
                raise ValueError("wrong sensitive target balance")
        for case in cases:
            text = case["text"]
            if not text.strip() or case["id"] in ids or text.casefold() in texts:
                raise ValueError("duplicate or empty case")
            ids.add(case["id"])
            texts.add(text.casefold())
            if split == "train":
                if (
                    case.get("query_types") != list(SENSITIVE_DESCRIPTIONS)
                    or case.get("supervision_policy") != SUPERVISION_POLICY
                ):
                    raise ValueError("wrong complete sensitive supervision")
            elif "query_types" in case or "supervision_policy" in case:
                raise ValueError("held-out supervision metadata")
            spans = case["pii"]
            if bool(spans) != case["group"].endswith(":positive"):
                raise ValueError("wrong group polarity")
            if not spans and case["keep"] != [text]:
                raise ValueError("negative must keep whole text")
            if split == "train" and case["group"] == "medical_treatment:positive":
                treatments = [s for s in spans if s["entity_type"] == "medical_treatment"]
                conditions = [s for s in spans if s["entity_type"] == "medical_condition"]
                if len(treatments) != 1 or conditions != [{**treatments[0], "entity_type": "medical_condition"}]:
                    raise ValueError("treatment assertion requires complete condition supervision")
            for span in spans:
                raw, value, start, end = span["entity_type"], span["text"], span["start"], span["end"]
                if raw not in labels or span["label"] != labels[raw].value:
                    raise ValueError("wrong schema label")
                if (
                    type(start) is not int
                    or type(end) is not int
                    or not 0 <= start < end <= len(text)
                    or text[start:end] != value
                    or not value.strip()
                    or len(TOKEN_PATTERN.findall(value)) > 8
                ):
                    raise ValueError("invalid span or token width")
                for other in spans:
                    if (
                        other is not span
                        and other["entity_type"] == raw
                        and max(start, other["start"]) < min(end, other["end"])
                    ):
                        raise ValueError("same-type span overlap")
                declared = {(s["start"], s["end"]) for s in spans if s["entity_type"] == raw and s["text"] == value}
                if set(_positions(text, value)) != declared:
                    raise ValueError("unannotated repeated positive fragment")
                gold[split].add(value.casefold())
            for fragment in case["keep"]:
                if not fragment.strip() or fragment not in text:
                    raise ValueError("invalid keep fragment")
                for start, end in _positions(text, fragment):
                    if any(max(start, s["start"]) < min(end, s["end"]) for s in spans):
                        raise ValueError("keep overlaps pii")
    for split in ("validation", "test"):
        others = set().union(*(values for name, values in gold.items() if name != split))
        if gold[split] & others:
            raise ValueError("cross-split gold overlap")
    if examples is not None:
        fresh = data["validation"] + data["test"]
        fresh_gold = gold["validation"] | gold["test"]
        for path in sorted(examples.rglob("*.jsonl")):
            if DATASET_VERSION in path.parts or "reports" in path.parts:
                continue
            for old in _read(path):
                if any(c["text"].casefold() == old["text"].casefold() for c in fresh):
                    raise ValueError(f"held-out text overlap: {path}")
                if any(value in old["text"].casefold() for value in fresh_gold):
                    raise ValueError(f"held-out gold in old text: {path}")
                if any(s["text"].casefold() in fresh_gold for s in old.get("pii", [])):
                    raise ValueError(f"old gold reused: {path}")


def write_repair_pilot_data(output: Path, examples: Path) -> dict[str, object]:
    """Freeze data, provenance, selection counts and content hashes."""
    data = build_repair_pilot_data(examples)
    sources = {name: hashlib.sha256((examples / name).read_bytes()).hexdigest() for name in PROVENANCE_CORPORA}
    output.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split, cases in data.items():
        payload = b"".join(_encode(c) + b"\n" for c in cases)
        (output / f"{split}.jsonl").write_bytes(payload)
        splits[split] = {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "count": len(cases),
            "languages": dict(Counter(c["lang"] for c in cases)),
            "groups": dict(sorted(Counter(c["group"] for c in cases).items())),
        }
    manifest: dict[str, object] = {
        "dataset": DATASET_VERSION,
        "synthetic_only": True,
        "schema": schema_metadata("sensitive-v1"),
        "supervision_policy": SUPERVISION_POLICY,
        "train_query_types": list(SENSITIVE_DESCRIPTIONS),
        "target_positive": 120,
        "target_negative": 120,
        "selection_counts": {
            "pilot_sensitive_positive": 48,
            "context_sensitive_positive": 72,
            "pilot_sensitive_negative": 48,
            "context_generic_negative": 36,
            "person_controls": 12,
            "email_controls": 12,
            "new_secret_controls": 12,
        },
        "source_sha256": sources,
        "splits": splits,
        "provenance": "Only pilot-v1/train and context-v2/train supply reused training rows. "
        "All 30 treatment assertions explicitly name an illness, symptom or injury and receive the same full "
        "assertion medical_condition annotation. No source text is rewritten. New controls and held-out tables "
        "are authored synthetic text. Old eval and held-out files are read only for leakage checks and hashes.",
        "limitations": "Small authored corpus; no real-world generalization claim. Regex word/punctuation width "
        "is at most eight; actual model tokenizer must be checked separately. Full four-target negatives include "
        "36 core-positive rows, which retain their true PERSON/EMAIL/SECRET gold but do not supervise core types. "
        "Base schema preservation requires frozen base parameters and separate training checks. "
        "Held-out gold records primary target only; treatment rows may also express a medical condition. "
        "Medical lexemes may recur; full private assertion gold is unseen. No model calls or downloads.",
    }
    (output / "manifest.json").write_bytes(json.dumps(manifest, ensure_ascii=False, indent=2).encode() + b"\n")
    return manifest
