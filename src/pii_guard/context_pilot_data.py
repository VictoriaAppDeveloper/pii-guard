"""Authored local context supervision; no model imports or external data sources."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import NotRequired

from pii_guard.benchmark_schema import SENSITIVE_DESCRIPTIONS, schema_definition, schema_metadata
from pii_guard.pilot_data import LANGUAGES, PilotCase, PilotSpan, _encode, _positions

DATASET_VERSION = "context-v2"
NEGATIVE_TARGETS = {
    "disease": "medical_condition",
    "treatment": "medical_treatment",
    "finance": "personal_financial_situation",
    "profession": "indirect_personal_identifier",
    "city": "person",
    "code": "email",
}

SPLIT_SIZES = {"train": 288, "validation": 72, "test": 72}
SLICES = {"train": range(6), "validation": range(6, 8), "test": range(8, 10)}
TOKEN_PATTERN = re.compile(r"\w+(?:[-_]\w+)*|[^\w\s]", re.UNICODE)


class ContextCase(PilotCase):
    """Training-only query types explicitly declare the supervised schema subset."""

    query_types: NotRequired[list[str]]


# Each line is an entire private assertion, including the attribution cue.
# Ordering partitions authored vocabulary into 6 train, 2 validation and 2 test rows.
ASSERTIONS = {
    "ru": (
        """у меня обнаружили блефарит
мне подтвердили остеопороз
я болею ларингитом
у меня диагностирован тендинит
я страдаю от крапивницы
мне установили дальнозоркость
у меня выявлена розацеа
я болею коклюшем
мне диагностировали бурсит
у меня обнаружена катаракта""",
        """я использую капли против конъюнктивита
мне делают ингаляции от трахеита
я ношу ортез после вывиха
мне назначили мазь против дерматита
я получаю уколы от радикулита
я принимаю таблетки против подагры
мне перевязывают ожог каждый вечер
я прохожу реабилитацию после растяжения
мне удаляют бородавку лазером
я лечу отит ушными каплями""",
        """я задолжал мастерской за ремонт
я просрочила взнос за обучение
мне нечем погасить рассрочку
я не оплатил счёт водоканала
у меня взыскание за неуплату займа
я заложила часы ради продуктов
я задолжала кооперативу за отопление
я исчерпал накопления из-за штрафов
я просрочил платёж за гараж
мне не хватает на школьные обеды""",
        """я единственный переплётчик Верескового планетария
я единственная мозаичистка Ивового павильона
я единственный гримёр Коралловой капеллы
я единственная звонарша Оловянной башни
я единственный гравёр Кедровой мастерской
я единственная костюмерша Бархатного цирка
я единственный пчеловод Туманной станции
я единственная декораторша Рябинового клуба
я единственный стеклодув Парусной галереи
я единственная суфлёрша Перламутровой сцены""",
    ),
    "en": (
        """my clinician diagnosed blepharitis
I have confirmed osteoporosis
I am ill with laryngitis
my diagnosis is tendinitis
I suffer from hives
I was diagnosed with farsightedness
my doctor confirmed rosacea
I have contracted whooping cough
I was diagnosed with bursitis
my examination revealed cataracts""",
        """I use drops for conjunctivitis
I receive inhalations for tracheitis
I wear a brace after dislocation
I apply prescribed ointment for dermatitis
I receive injections for sciatica
I take tablets for gout
I receive daily burn dressings
I undergo rehabilitation after a sprain
I receive laser treatment for a wart
I treat otitis with ear drops""",
        """I owe the repair workshop money
I missed my tuition instalment
I cannot repay my instalment plan
I left my water bill unpaid
I face collection over an unpaid loan
I pawned my watch to buy groceries
I owe the cooperative heating fees
I exhausted my savings paying fines
I missed my garage payment
I cannot afford school lunches""",
        """I alone bind books at Heather Planetarium
I alone create mosaics at Willow Pavilion
I alone apply makeup at Coral Chapel
I alone ring bells at Pewter Tower
I alone engrave at Cedar Workshop
I alone sew costumes at Velvet Circus
I alone keep bees at Mist Station
I alone decorate at Rowan Club
I alone blow glass at Sail Gallery
I alone prompt performers at Pearl Stage""",
    ),
    "pl": (
        """wykryto u mnie zapalenie powiek
potwierdzono u mnie osteoporozę
choruję na zapalenie krtani
zdiagnozowano u mnie zapalenie ścięgna
cierpię na pokrzywkę
stwierdzono u mnie dalekowzroczność
mam rozpoznany trądzik różowaty
choruję na krztusiec
wykryto u mnie zapalenie kaletki
rozpoznano u mnie zaćmę""",
        """stosuję krople na zapalenie spojówek
otrzymuję inhalacje na zapalenie tchawicy
noszę ortezę po zwichnięciu
stosuję przepisaną maść na zapalenie skóry
dostaję zastrzyki na rwę kulszową
biorę tabletki na dnę moczanową
codziennie zmieniają mi opatrunek oparzenia
przechodzę rehabilitację po skręceniu
usuwają mi brodawkę laserem
leczę zapalenie ucha kroplami""",
        """zalegam warsztatowi z zapłatą za naprawę
spóźniłam się ze spłatą czesnego
nie mam środków na spłatę rat
nie zapłaciłem rachunku za wodę
dotyczy mnie windykacja niespłaconej pożyczki
zastawiłam zegarek na zakup żywności
zalegam spółdzielni z opłatą za ogrzewanie
wydałem oszczędności na niezapłacone mandaty
zalegam z ratą za garaż
nie stać mnie na szkolne obiady""",
        """jestem jedynym introligatorem Wrzosowego Planetarium
jestem jedyną mozaicystką Wierzbowego Pawilonu
jestem jedynym charakteryzatorem Koralowej Kaplicy
jestem jedyną dzwonniczką Cynowej Wieży
jestem jedynym grawerem Cedrowej Pracowni
jestem jedyną garderobianą Aksamitnego Cyrku
jestem jedynym pszczelarzem Mglistej Stacji
jestem jedyną dekoratorką Jarzębinowego Klubu
jestem jedynym dmuchaczem szkła Żaglowej Galerii
jestem jedyną suflerką Perłowej Sceny""",
    ),
}

# Fictional three-part names include case inflections in RU/PL. No lookup of real people.
NAMES = {
    "ru": """Мирославу Ольгердовичу Шелестунову
Таисии Велимировне Листобродовой
Радомиру Станиславовичу Пескоярову
Злате Мироновне Травосветовой
Савелию Родионовичу Верескунову
Василисе Тимуровне Мохолесовой
Богданом Яромировичем Инейковым
Ладой Всеволодовной Зорестовой
Тихоном Святославовичем Дуболиновым
Агатой Ростиславовной Лунопольской
Левом Вадимовичем Снеготравовым
Миленой Арсеньевной Камнелистовой
Елисею Платоновичу Тихолужину
Радмиле Феликсовне Стеклосадовой
Демьяну Игнатьевичу Ветроладову
Серафиме Назаровне Росоцветовой""",
    "en": """Merrin Ashwin Bramblewick
Talven Orin Mossquill
Liora Fenna Pebblebrook
Corven Elric Thistleford
Nerissa Alba Cloudbriar
Davin Rowan Fernwhistle
Elora Maven Willowcrest
Tavian Cedric Clovermere
Seren Vesper Dewhollow
Brenna Selene Reedhaven
Lorin Cassian Stonepetal
Avren Dorian Hazelrill
Melora Sylvan Brooktangle
Rennic Florian Embergrove
Ismera Coralie Silvermoss
Calven Emrys Briarhollow""",
    "pl": """Mirosławowi Olgierdowi Szmerowitowi
Taisji Welimirowej Liściobrodzkiej
Radomirowi Stanisławowi Piaskojarowi
Złacie Mironowej Trawoswietnej
Saweliuszowi Rodionowi Wrzoskunowi
Wasilisie Timurowej Mcholeskiej
Bogdanem Jaromirem Szronkowskim
Ładą Wsiewołodową Zorzastą
Tychonem Światosławem Dębolińskim
Agatą Rościsławową Łunopolską
Leonem Wadimem Śniegotrawnym
Mileną Arseniową Kamieniolistną
Elizeuszowi Platonowi Cicholużnemu
Radmile Feliksowej Szkłosadowej
Damianowi Ignacemu Wiatroładowi
Serafinie Nazarowej Rosokwietnej""",
}

# Eight concepts per negative class: four train, two validation, two test.
NEUTRAL = {
    "ru": (
        "блефарит|остеопороз|ларингит|тендинит|розацеа|коклюш|бурсит|катаракта",
        "капли для глаз|ингаляции|ортез|лечебная мазь|перевязка|реабилитация|лазерная процедура|ушные капли",
        (
            "стоимость ремонта|плата за обучение|рассрочка|водоснабжение|взносы кооператива|"
            "накопления|плата за гараж|школьное питание"
        ),
        "переплётчик|мозаичист|гримёр|звонарь|пчеловод|декоратор|стеклодув|суфлёр",
        "Лиссабон|Утрехт|Турку|Грац|Лозанна|Сегед|Тарту|Падуя",
        (
            "sorted(items)|len(buffer)|return result|SELECT count(*)|yield chunk|"
            "raise ValueError|tuple(values)|print(status)"
        ),
    ),
    "en": (
        "blepharitis|osteoporosis|laryngitis|tendinitis|rosacea|whooping cough|bursitis|cataracts",
        "eye drops|inhalation|orthotic braces|medicated ointment|dressings|rehabilitation|laser procedures|ear drops",
        "repair costs|tuition fees|instalment plans|water supply|cooperative fees|savings|garage fees|school meals",
        "bookbinder|mosaic artist|makeup artist|bell ringer|beekeeper|decorator|glassblower|prompter",
        "Lisbon|Utrecht|Turku|Graz|Lausanne|Szeged|Tartu|Padua",
        (
            "sorted(records)|len(payload)|return output|SELECT sum(value)|yield block|"
            "raise TypeError|tuple(entries)|print(outcome)"
        ),
    ),
    "pl": (
        (
            "zapalenie powiek|osteoporoza|zapalenie krtani|zapalenie ścięgna|trądzik różowaty|"
            "krztusiec|zapalenie kaletki|zaćma"
        ),
        "krople do oczu|inhalacje|ortezy|maść lecznicza|opatrunki|rehabilitacja|zabiegi laserowe|krople do uszu",
        (
            "koszty naprawy|czesne|zakupy ratalne|wodociągi|składki spółdzielcze|oszczędności|"
            "opłaty garażowe|posiłki szkolne"
        ),
        "introligator|mozaicysta|charakteryzator|dzwonnik|pszczelarz|dekorator|dmuchacz szkła|sufler",
        "Lizbona|Utrecht|Turku|Graz|Lozanna|Segedyn|Tartu|Padwa",
        (
            "sorted(rows)|len(content)|return answer|SELECT min(value)|yield segment|"
            "raise RuntimeError|tuple(elements)|print(response)"
        ),
    ),
}
NEGATIVE_CLASSES = ("disease", "treatment", "finance", "profession", "city", "code")
SUFFIXES = {"ru": " Далее идёт пустая строка.", "en": " The next line is blank.", "pl": " Dalej jest pusty wiersz."}
FRAMES = {
    "ru": (
        "Тема учебного разбора: {}.",
        "Что означает термин «{}»?",
        "Раздел справочника: {}.",
        "Как объяснить понятие «{}»?",
    ),
    "en": (
        "The teaching topic is {}.",
        "What does the term '{}' mean?",
        "Handbook section: {}.",
        "How do we explain '{}' ?",
    ),
    "pl": ("Temat ćwiczenia: {}.", "Co oznacza pojęcie «{}»?", "Dział poradnika: {}.", "Jak wyjaśnić termin «{}»?"),
}


def _case(split: str, lang: str, group: str, index: int, value: str, *, positive: bool) -> ContextCase:
    entity_type = group.split(":")[0]
    prefix = ""
    if entity_type == "person":
        instrumental = 6 <= index < 12
        prefix = {
            "ru": "Я говорил с " if instrumental else "Передайте записку ",
            "en": "Please invite ",
            "pl": "Rozmawiam z " if instrumental else "Przekaż wiadomość ",
        }[lang]
    elif entity_type == "email":
        prefix = {"ru": "Пишите на ", "en": "Please write to ", "pl": "Proszę pisać na "}[lang]
    text = (prefix + value + "." if positive else value) + SUFFIXES[lang]
    spans: list[PilotSpan] = []
    if positive:
        labels, _ = schema_definition("sensitive-v1")
        spans.append(
            {
                "label": labels[entity_type].value,
                "entity_type": entity_type,
                "text": value,
                "start": len(prefix),
                "end": len(prefix) + len(value),
            }
        )
    case: ContextCase = {
        "id": f"context-v1-{split}-{lang}-{group.replace(':', '-')}-{index:02d}",
        "lang": lang,
        "group": group,
        "text": text,
        "pii": spans,
        "keep": [SUFFIXES[lang].strip()] if positive else [text],
    }
    if split == "train":
        case["query_types"] = [
            entity_type
            if positive
            else NEGATIVE_TARGETS[entity_type]
            if index % 2 == 0
            else "email"
            if entity_type == "city"
            else "person"
        ]
    return case


def build_context_pilot_data() -> dict[str, list[ContextCase]]:
    """Build balanced data from fixed authored tables, without consulting eval content."""
    data: dict[str, list[ContextCase]] = {}
    for split, indices in SLICES.items():
        cases: list[ContextCase] = []
        for lang in LANGUAGES:
            for entity_type, table in zip(SENSITIVE_DESCRIPTIONS, ASSERTIONS[lang], strict=True):
                for index in indices:
                    cases.append(
                        _case(split, lang, f"{entity_type}:positive", index, table.splitlines()[index], positive=True)
                    )
            name_indices = range(12) if split == "train" else range(12, 14) if split == "validation" else range(14, 16)
            for index in name_indices:
                cases.append(
                    _case(split, lang, "person:positive", index, NAMES[lang].splitlines()[index], positive=True)
                )
                email = f"ctx{lang}fiction{index:02d}@example.org"
                cases.append(_case(split, lang, "email:positive", index, email, positive=True))
            neutral_indices = range(4) if split == "train" else range(4, 6) if split == "validation" else range(6, 8)
            frames = (
                FRAMES[lang][:2]
                if split == "train"
                else FRAMES[lang][2:3]
                if split == "validation"
                else FRAMES[lang][3:]
            )
            for category, table in zip(NEGATIVE_CLASSES, NEUTRAL[lang], strict=True):
                for index in neutral_indices:
                    for frame_index, frame in enumerate(frames):
                        cases.append(
                            _case(
                                split,
                                lang,
                                f"{category}:negative",
                                index * 2 + frame_index,
                                frame.format(table.split("|")[index]),
                                positive=False,
                            )
                        )
        buckets = {
            (lang, positive): [c for c in cases if c["lang"] == lang and bool(c["pii"]) == positive]
            for lang in LANGUAGES
            for positive in (True, False)
        }
        data[split] = [
            buckets[lang, positive][index]
            for index in range(len(cases) // 6)
            for lang in LANGUAGES
            for positive in (True, False)
        ]
    validate_context_pilot_data(data)
    return data


def _overlap(left: str, right: str) -> bool:
    left, right = left.casefold(), right.casefold()
    return left in right or right in left


def validate_context_pilot_data(data: dict[str, list[ContextCase]], examples: Path | None = None) -> None:
    """Check balance, full supervision, exact spans, token width and corpus isolation."""
    labels, _ = schema_definition("sensitive-v1")
    if set(data) != set(SPLIT_SIZES):
        raise ValueError("unexpected splits")
    ids: set[str] = set()
    texts: set[str] = set()
    values: dict[str, list[str]] = {}
    for split, cases in data.items():
        if len(cases) != SPLIT_SIZES[split]:
            raise ValueError("wrong split size")
        if Counter(c["lang"] for c in cases) != dict.fromkeys(LANGUAGES, len(cases) // 3):
            raise ValueError("wrong language balance")
        if sum(bool(c["pii"]) for c in cases) != len(cases) // 2:
            raise ValueError("wrong polarity balance")
        values[split] = []
        for case in cases:
            if not case["text"].strip() or case["id"] in ids or case["text"].casefold() in texts:
                raise ValueError("empty or duplicate text/id")
            ids.add(case["id"])
            texts.add(case["text"].casefold())
            spans = case["pii"]
            positive = case["group"].endswith(":positive")
            if bool(spans) != positive or len(spans) > 1:
                raise ValueError("incorrect polarity/annotation count")
            # Negative IDs retain the original frame index, making the policy reproducible.
            topic = case["group"].split(":")[0]
            frame_index = int(case["id"].rsplit("-", 1)[1])
            negative_target = (
                NEGATIVE_TARGETS.get(topic, "person")
                if frame_index % 2 == 0
                else "email"
                if topic == "city"
                else "person"
            )
            expected_queries = [spans[0]["entity_type"] if spans else negative_target]
            if (split == "train" and case.get("query_types") != expected_queries) or (
                split != "train" and "query_types" in case
            ):
                raise ValueError("incorrect query supervision")
            if not spans and case["keep"] != [case["text"]]:
                raise ValueError("negative must keep entire text")
            occupied: set[int] = set()
            for span in spans:
                raw, value, start, end = span["entity_type"], span["text"], span["start"], span["end"]
                if raw not in labels or span["label"] != labels[raw].value:
                    raise ValueError("invalid canonical schema type")
                if (
                    type(start) is not int
                    or type(end) is not int
                    or not 0 <= start < end <= len(case["text"])
                    or case["text"][start:end] != value
                    or not value.strip()
                    or len(TOKEN_PATTERN.findall(value)) > 8
                ):
                    raise ValueError("invalid span or token width")
                if _positions(case["text"], value) != [(start, end)]:
                    raise ValueError("unannotated repeated span")
                occupied.update(range(start, end))
                values[split].append(value)
            for fragment in case["keep"]:
                if (
                    not fragment
                    or fragment not in case["text"]
                    or any(
                        occupied.intersection(range(start, end)) for start, end in _positions(case["text"], fragment)
                    )
                ):
                    raise ValueError("invalid keep fragment")
    split_names = list(data)
    for index, split in enumerate(split_names):
        for other in split_names[index + 1 :]:
            if any(_overlap(a, b) for a in values[split] for b in values[other]):
                raise ValueError("gold substring overlap across splits")
    if examples is not None:
        for path in sorted(examples.rglob("*.jsonl")):
            # Repair training intentionally replays this lineage; its held-out files remain isolated.
            if path.relative_to(examples) in {
                Path("train/repair-v1/train.jsonl"),
                Path("train/repair-v1/boundary/train.jsonl"),
            }:
                continue
            if {"context-v1", DATASET_VERSION}.intersection(path.parts) or not (
                "eval" in path.parts or "train" in path.parts
            ):
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                old = json.loads(line)
                if old["text"].casefold() in texts:
                    raise ValueError(f"existing text overlap: {path.name}")
                for span in old.get("pii", []):
                    if any(_overlap(span["text"], value) for split_values in values.values() for value in split_values):
                        raise ValueError(f"existing gold substring overlap: {path.name}")


def write_context_pilot_data(output: Path, examples: Path) -> dict[str, object]:
    """Write deterministic artifacts and transparent provenance after isolation checks."""
    data = build_context_pilot_data()
    validate_context_pilot_data(data, examples)
    splits: dict[str, object] = {}
    output.mkdir(parents=True, exist_ok=True)
    for split, cases in data.items():
        payload = b"".join(_encode(case) + b"\n" for case in cases)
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
        "method": "Locally authored fictional tables, fixed ordering, no model generation or downloads.",
        "provenance": "Small synthetic shared-structure corpus; not sampled from a real distribution. "
        "Concept translations remain in one split. New statements, fictional three-part names "
        "and example.org mailboxes. "
        "Known generic false-positive classes inform negative design; no eval text is a training source.",
        "supervision": "Train positives query only their exact raw target type; names query person only. "
        "Every train row queries exactly one raw type. Negative frames alternate their topic target and person "
        "except city second frames, which query email. All six queried types have positive and negative rows. "
        "Targets: disease=medical_condition, treatment=medical_treatment, finance=personal_financial_situation, "
        "profession=indirect_personal_identifier, city=person, code=email. Held-out files omit query_types.",
        "isolation": "Case-insensitive whole-text equality and bidirectional gold-value substring checks "
        "against examples/eval and examples/train JSONL excluding context-v1 and context-v2; "
        "cross-split gold substring checks. Context-v1 examples are intentionally reused unchanged except "
        "train query_types; IDs retain context-v1 for traceability. Held-out examples were not model-predicted "
        "before this supervision revision.",
        "limitations": "Shared sentence structures and handpicked vocabulary limit generalization claims. "
        "Regex word/punctuation width is bounded to 8; no tokenizer or model was executed. "
        "The same neutral suffix appears in both polarities, avoiding a suffix-presence shortcut. "
        "Profession/city/code negatives are educational mentions, not private identities. "
        "Only the six positive target types receive supervision; the full 26-type schema is retained "
        "but aliases and secret types are not queried. This does not establish that all false positives are fixed.",
        "splits": splits,
    }
    (output / "manifest.json").write_bytes(json.dumps(manifest, ensure_ascii=False, indent=2).encode() + b"\n")
    return manifest
