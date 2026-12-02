"""Authored eight-token role boundaries, appended to the frozen repair training set."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from pii_guard.benchmark_schema import SENSITIVE_DESCRIPTIONS
from pii_guard.context_pilot_data import TOKEN_PATTERN
from pii_guard.pilot_data import LANGUAGES, _encode
from pii_guard.repair_pilot_data import SUPERVISION_POLICY, RepairCase, _new_case, _read

ORIGINAL_TRAIN_SHA256 = "c104bf4679a0384757a27a846a632e61a0cf4aaf5d0c3e2ac7c383bad2ad4109"
DATASET_VERSION = "repair-v1-boundary"
ROLE = "indirect_personal_identifier"
# Each complete identifying role is eight plain words, including a fictional two-word workplace.
ROLES = {
    "ru": (
        "единственный ночной реставратор витражей старой мастерской Медной Заводи",
        "единственный вечерний шлифовщик линз новой лаборатории Солнечной Излучины",
        "единственный ночной хранитель рукописей старого хранилища Воскового Берега",
        "единственный вечерний укладчик мозаик нового ателье Гранатовой Лощины",
        "единственный ночной наладчик механизмов старой фабрики Песчаного Ключа",
        "единственный вечерний мастер гобеленов новой студии Бирюзового Устья",
        "единственный ночной сборщик телескопов старой мануфактуры Золотистой Косы",
        "единственный вечерний оформитель декораций новой артели Лазурного Оврага",
    ),
    "en": (
        "sole overnight restorer of mosaics at Brass Orchard",
        "sole evening polisher of lenses at Sunlit Reach",
        "sole overnight keeper of manuscripts at Wax Shore",
        "sole evening setter of tiles at Garnet Hollow",
        "sole overnight adjuster of mechanisms at Sandy Spring",
        "sole evening maker of tapestries at Turquoise Estuary",
        "sole overnight assembler of telescopes at Golden Spit",
        "sole evening designer of scenery at Azure Ravine",
    ),
    "pl": (
        "jedyny nocny konserwator mozaik starej pracowni Miedzianej Zatoki",
        "jedyny wieczorny szlifierz soczewek nowego laboratorium Słonecznego Zakola",
        "jedyny nocny opiekun rękopisów starego magazynu Woskowego Brzegu",
        "jedyny wieczorny układacz kafelków nowego atelier Granatowej Kotliny",
        "jedyny nocny nastawiacz mechanizmów starej fabryki Piaszczystego Źródła",
        "jedyny wieczorny twórca gobelinów nowego studia Turkusowego Ujścia",
        "jedyny nocny monter teleskopów starej manufaktury Złocistej Mierzei",
        "jedyny wieczorny projektant dekoracji nowej spółdzielni Lazurowego Wąwozu",
    ),
}
PREFIXES = {
    "ru": ("Я работаю как ", "Моя должность — ", "В коллективе я работаю как ", "Свою роль описываю так: "),
    "en": ("I work as the ", "My position is the ", "At work I am the ", "My current role is the "),
    "pl": ("Pracuję jako ", "Moja rola to ", "W zespole pracuję jako ", "Moje stanowisko to "),
}
DEFINITIONS = {
    "ru": (
        "Реставратор витражей восстанавливает стеклянные композиции.",
        "Шлифовщик линз обрабатывает оптические поверхности.",
        "Хранитель рукописей обеспечивает сохранность старых документов.",
        "Укладчик мозаик закрепляет небольшие элементы на основе.",
        "Наладчик механизмов регулирует работу оборудования.",
        "Мастер гобеленов создаёт тканые изображения.",
        "Сборщик телескопов соединяет оптические и механические детали.",
        "Оформитель декораций подготавливает оформление сцены.",
    ),
    "en": (
        "A mosaic restorer repairs decorative compositions.",
        "A lens polisher shapes optical surfaces.",
        "A manuscript keeper preserves old documents.",
        "A tile setter fixes small pieces onto a surface.",
        "A mechanism adjuster calibrates equipment.",
        "A tapestry maker creates woven images.",
        "A telescope assembler joins optical and mechanical components.",
        "A scenery designer prepares stage decorations.",
    ),
    "pl": (
        "Konserwator mozaik naprawia dekoracyjne kompozycje.",
        "Szlifierz soczewek obrabia powierzchnie optyczne.",
        "Opiekun rękopisów chroni stare dokumenty.",
        "Układacz kafelków mocuje drobne elementy na podłożu.",
        "Nastawiacz mechanizmów reguluje działanie urządzeń.",
        "Twórca gobelinów wykonuje tkane obrazy.",
        "Monter teleskopów łączy części optyczne i mechaniczne.",
        "Projektant dekoracji przygotowuje oprawę sceny.",
    ),
}

# Additional classes preserve place-first order and include quotation punctuation in gold.
EXTRA_ROLES = {
    "ru": (
        "В мастерской Латунный Сад только я чиню часы",
        "На фабрике Сахарный Берег только я шлифую линзы",
        "единственный ночной картограф станции «Латунная Переправа»",
        "единственный вечерний настройщик станции «Багряная Терраса»",
    ),
    "en": (
        "At Cobalt Harbour only I restore antique globes",
        "At Scarlet Meadow only I calibrate brass compasses",
        "sole night cartographer at «Opal Landing»",
        "sole evening tuner at «Scarlet Terrace»",
    ),
    "pl": (
        "W pracowni Mosiężny Ogród tylko ja naprawiam zegary",
        "W fabryce Cukrowy Brzeg tylko ja szlifuję soczewki",
        "jedyny nocny kartograf stacji «Opalowa Przystań»",
        "jedyny wieczorny stroiciel stacji «Szkarłatny Taras»",
    ),
}
EXTRA_DEFINITIONS = {
    "ru": (
        "Часовщик разбирает и ремонтирует часовые механизмы.",
        "Оптические линзы шлифуют для получения нужной кривизны.",
        "Картограф составляет схемы местности для учебных атласов.",
        "Настройщик проверяет точность звучания музыкальных инструментов.",
    ),
    "en": (
        "Antique globe restoration repairs old geographical models.",
        "Compass calibration corrects errors in direction readings.",
        "Cartographers draw maps for educational atlases.",
        "Tuners check the pitch of musical instruments.",
    ),
    "pl": (
        "Zegarmistrz rozbiera i naprawia mechanizmy zegarowe.",
        "Soczewki szlifuje się dla uzyskania odpowiedniej krzywizny.",
        "Kartograf tworzy mapy do atlasów edukacyjnych.",
        "Stroiciel sprawdza wysokość dźwięku instrumentów muzycznych.",
    ),
}
PLACE_PREFIXES = {"ru": "Расскажу о работе: ", "en": "Here is my work update: ", "pl": "Opisuję swoją pracę: "}


def _source(examples: Path) -> Path:
    return examples / "train/repair-v1/train.jsonl"


def build_repair_boundary_data(examples: Path) -> list[RepairCase]:
    """Append 36 fictional role assertions and 36 matched occupation definitions."""
    cases = _read(_source(examples))
    for lang in LANGUAGES:
        for index, (value, definition) in enumerate(zip(ROLES[lang], DEFINITIONS[lang], strict=True)):
            for positive in (True, False):
                text = PREFIXES[lang][index % 4] + value + "." if positive else definition
                case = _new_case(
                    "boundary", lang, ROLE if positive else "profession", index, value if positive else "", text
                )
                case["query_types"] = list(SENSITIVE_DESCRIPTIONS)
                case["supervision_policy"] = SUPERVISION_POLICY
                cases.append(case)
    for lang in LANGUAGES:
        for index, (value, definition) in enumerate(zip(EXTRA_ROLES[lang], EXTRA_DEFINITIONS[lang], strict=True), 8):
            prefix = PLACE_PREFIXES[lang] if index < 10 else PREFIXES[lang][index % 4]
            for positive in (True, False):
                text = prefix + value + "." if positive else definition
                case = _new_case(
                    "boundary", lang, ROLE if positive else "profession", index, value if positive else "", text
                )
                case["query_types"] = list(SENSITIVE_DESCRIPTIONS)
                case["supervision_policy"] = SUPERVISION_POLICY
                cases.append(case)
    validate_repair_boundary_data(cases, examples)
    return cases


def validate_repair_boundary_data(cases: list[RepairCase], examples: Path) -> None:
    """Enforce immutable replay, complete policy, exact boundaries and fresh augmentations."""
    original = _source(examples).read_bytes()
    if hashlib.sha256(original).hexdigest() != ORIGINAL_TRAIN_SHA256:
        raise ValueError("original repair training bytes changed")
    if len(cases) != 312 or cases[:240] != _read(_source(examples)):
        raise ValueError("training must preserve the original 240 rows exactly")
    new = cases[240:]
    ids = [c["id"] for c in cases]
    texts = [c["text"].casefold() for c in cases]
    if len(set(ids)) != len(ids) or len(set(texts)) != len(texts):
        raise ValueError("duplicate training text or id")
    if Counter(c["lang"] for c in new) != dict.fromkeys(LANGUAGES, 24):
        raise ValueError("wrong augmentation language balance")
    if sum(any(s["entity_type"] in SENSITIVE_DESCRIPTIONS for s in c["pii"]) for c in cases) != 156:
        raise ValueError("wrong sensitive target balance")
    for lang in LANGUAGES:
        if sum(bool(c["pii"]) for c in new if c["lang"] == lang) != 12:
            raise ValueError("wrong augmentation polarity balance")
    for case in cases:
        if (
            case.get("query_types") != list(SENSITIVE_DESCRIPTIONS)
            or case.get("supervision_policy") != SUPERVISION_POLICY
        ):
            raise ValueError("wrong complete supervision")
    for case in new:
        text, spans = case["text"], case["pii"]
        if not spans:
            if case["group"] != "profession:negative" or case["keep"] != [text]:
                raise ValueError("generic definition must preserve complete text")
            continue
        if len(spans) != 1 or case["group"] != f"{ROLE}:positive":
            raise ValueError("wrong role annotation count or group")
        span = spans[0]
        value, start, end = span["text"], span["start"], span["end"]
        index = int(case["id"].rsplit("-", 1)[1])
        quoted = index >= 10
        place_first = 8 <= index < 10
        if (
            span["entity_type"] != ROLE
            or span["label"] != "OTHER"
            or type(start) is not int
            or type(end) is not int
            or not 0 < start < end <= len(text)
            or text[start:end] != value
            or len(value.split()) != (6 if quoted else 8)
            or len(TOKEN_PATTERN.findall(value)) != 8
        ):
            raise ValueError("role gold must be exact eight regex tokens after personal cue")
        if place_first:
            if {"ru": "только я ", "en": "only I ", "pl": "tylko ja "}[case["lang"]] not in value:
                raise ValueError("place-first role must retain later uniqueness assertion")
        elif not value.startswith({"ru": "единственный ", "en": "sole ", "pl": "jedyny "}[case["lang"]]):
            raise ValueError("role must start at unique qualifier")
        if quoted and (value.count("«") != 1 or value.count("»") != 1 or not value.endswith("»")):
            raise ValueError("quoted workplace must retain both quotation marks")
        if case["keep"] != [text[:start].strip(), "."]:
            raise ValueError("personal cue and punctuation must remain outside role gold")
    # Existing corpora are read only to reject leakage, never to author augmentations.
    new_gold = {s["text"].casefold() for c in new for s in c["pii"]}
    new_text = {c["text"].casefold() for c in new}
    for path in sorted(examples.rglob("*.jsonl")):
        if "reports" in path.parts or path.relative_to(examples) == Path("train/repair-v1/boundary/train.jsonl"):
            continue
        for old in _read(path):
            if old["text"].casefold() in new_text or any(v in old["text"].casefold() for v in new_gold):
                raise ValueError(f"augmentation overlaps existing corpus: {path}")
            if any(s["text"].casefold() in new_gold for s in old.get("pii", [])):
                raise ValueError(f"augmentation reuses existing gold: {path}")


def write_repair_boundary_data(output: Path, examples: Path) -> dict[str, object]:
    """Write only training augmentation; retain the original unexposed held-out splits."""
    cases = build_repair_boundary_data(examples)
    original = _source(examples).read_bytes()
    payload = original + b"".join(_encode(c) + b"\n" for c in cases[240:])
    output.mkdir(parents=True, exist_ok=True)
    (output / "train.jsonl").write_bytes(payload)
    additions = cases[240:]
    manifest: dict[str, object] = {
        "dataset": DATASET_VERSION,
        "synthetic_only": True,
        "count": 312,
        "original_train_sha256": ORIGINAL_TRAIN_SHA256,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "augmentation_sha256": hashlib.sha256(payload[len(original) :]).hexdigest(),
        "original_rows": 240,
        "new_positive": 36,
        "new_negative": 36,
        "target_positive": 156,
        "target_negative": 156,
        "augmentation_languages": dict(Counter(c["lang"] for c in additions)),
        "augmentation_gold_token_counts": dict(
            Counter(len(TOKEN_PATTERN.findall(s["text"])) for c in additions for s in c["pii"])
        ),
        "augmentation_gold": [{"id": c["id"], "gold": c["pii"]} for c in additions],
        "query_types": list(SENSITIVE_DESCRIPTIONS),
        "supervision_policy": SUPERVISION_POLICY,
        "heldout": {
            split: {
                "path": f"../{split}.jsonl",
                "sha256": hashlib.sha256((_source(examples).parent / f"{split}.jsonl").read_bytes()).hexdigest(),
            }
            for split in ("validation", "test")
        },
        "intent": "Fix the boundary class exposed by the old regression: personal cue remains outside an "
        "eight-token identifying role. Add place-first assertions and quoted workplace names, retaining "
        "both quotation tokens in gold. Author new role/workplace combinations without copying evaluation "
        "text or gold. Append matched generic profession definitions. Original 240 rows stay byte-identical.",
        "limitations": "Training-only bounded correction based on an old regression class, before new held-out "
        "predictions. All 36 new gold spans contain eight regex word/punctuation tokens, including quotes "
        "where present; actual model splitter "
        "must be verified separately. Small authored template set; does not establish generalization. "
        "No new validation/test split, no model calls, no downloads.",
    }
    (output / "manifest.json").write_bytes(json.dumps(manifest, ensure_ascii=False, indent=2).encode() + b"\n")
    return manifest
