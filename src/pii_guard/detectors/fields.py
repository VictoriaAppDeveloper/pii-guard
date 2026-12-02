"""Explicitly labelled credentials and identifiers, without guessing their country.

These rules recognize field/value syntax. They do not classify diagnoses, names,
opinions or other semantic content; that is the local language model's job.
"""

from __future__ import annotations

import re

from pii_guard.types import Label, Span

CREDENTIAL_KEYS = (
    r"password|passwd|pwd|secret|api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|"
    r"client[_-]?secret|token|session(?:id|[_-]?id|[_-]?token)?|aws_secret_access_key|"
    r"пароль|passwort|mot de passe"
)
CREDENTIAL_FIELD = re.compile(rf"(?i)(?<![\w.])(?:{CREDENTIAL_KEYS})[\"']?\s*[:=]\s*")
CREDENTIAL_VALUE = re.compile(
    r"""(?:"(?P<double>(?:\\.|[^"\\\r\n])*)"|'(?P<single>(?:\\.|[^'\\\r\n])*)'|"""
    r"""(?P<bare>[^\s,;\"'{}]+)|["'](?P<truncated>[^\r\n]+))"""
)
# Only clear executable references/placeholders are excluded, never arbitrary dotted passwords.
REFERENCE = re.compile(
    r"(?i)(?:os\.(?:environ|getenv)|(?:process\.env|config|settings|self|env)\.|"
    r"(?:getenv|environ)\(|\$\{|<[^>]+>$|\[[A-Z_]+\]$)"
)
EMPTY_VALUES = frozenset({"", "none", "null", "undefined", "true", "false"})
# Delimiters are special only inside URL parameters: an ordinary unquoted
# password can legitimately contain both '&' and '#'.
URL_QUERY = re.compile(r"""(?i)(?<![\w+.-])[a-z][a-z0-9+.-]*://[^\s?#<>"'{}]*\?(?P<parameters>[^\s#<>"'{}]*)""")
QUERY_DELIMITER = re.compile(r"[&#]")
FIELD_SEPARATOR = r"""["']?\s*(?::|=)\s*"""
QUOTED_VALUE = r'''"(?P<double>(?:\\.|[^"\\\r\n])*)"''' + r"|'(?P<single>(?:\\.|[^'\\\r\n])*)'"

# Label → unambiguous field names → allowable value syntax.
FIELDS: tuple[tuple[Label, str, str], ...] = (
    # Explicit sensitive fields can be masked without interpreting medical or
    # political language. Free-form statements still require the local model.
    (
        Label.OTHER,
        r"(?:(?:my|patient(?:'s)?)\s+)?(?:diagnosis|treatment|genetic\s+test\s+result|"
        r"sexual\s+orientation|religion|political\s+(?:beliefs|opinions))|"
        r"(?:(?:мой|моя|мо[её]|мои)\s+)?(?:диагноз|лечение|сексуальная\s+ориентация|религия|политические\s+взгляды)|"
        r"(?:confidential|NDA\s+protected|internal\s+production)\s+[^:\r\n=]{1,60}",
        r"[^\r\n;]+",
    ),
    (Label.FINANCIAL, r"(?:my\s+)?salary|(?:моя\s+)?зарплата", r"[^\r\n;]+"),
    (
        Label.GOV_ID,
        r"(?:номер\s+)?(?:загранпаспорт|паспорт|документ[а-я]*|водительск[а-я ]+удостоверени[а-я]*)|"
        r"passport(?:\s+(?:number|no\.?))?|document\s+(?:number|id)|national\s+register\s+number|"
        r"РНОКПП|ИИН|BSN|NIF|personnummer|henkilötunnus|fødselsnummer|CNP|rodné\s+číslo|"
        r"CPF|SIN|TFN|Aadhaar|PAN|マイナンバー|주민등록번호|身份证|NRIC|South\s+African\s+ID|"
        r"T\.C\.\s*Kimlik\s*No|CURP|Emirates\s+ID|תעודת\s+זהות",
        r"(?=[\w./-]*\d)[\w./-]+(?:[ \t]+\d[\w./-]*){0,5}",
    ),
    (
        Label.SECRET,
        r"(?:card\s+)?PIN|PIN\s+карты|OTP|одноразовый\s+код(?:\s+входа)?|"
        r"(?:recovery|backup)\s+code|password\s+hash|X-Amz-Signature|signature|sig",
        r"[\w$./+=-]+",
    ),
    (
        Label.SECRET,
        r"(?:wallet\s+)?(?:recovery|seed)\s+phrase",
        r"[^\r\n\"';,&]+",
    ),
    (
        Label.FINANCIAL,
        r"CVV2?|CVC2?|card\s+expiry|(?:personal\s+)?bank\s+account(?:\s+number)?|"
        r"(?:личный\s+)?банковский\s+сч[её]т|(?:private\s+)?wallet\s+address",
        r"[\w]+(?:[ /-]\d+){0,6}",
    ),
    (Label.USERNAME, r"user|username|login|логин|Telegram", r"@?[\w.-]+"),
    (
        Label.OTHER,
        r"MAC(?:\s+address)?|IMEI|IMSI|advertising\s+identifier|VIN|(?:мой\s+)?госномер|"
        r"(?:patient\s+)?(?:record|medical\s+record)\s+number|fingerprint\s+template",
        r"[\w]+(?:[:-]\w+){0,8}",
    ),
    (Label.ADDRESS, r"(?:my\s+)?(?:exact\s+)?(?:location|coordinates)|GPS", r"[-+]?\d{1,3}\.\d+[, ]+[-+]?\d{1,3}\.\d+"),
)
COMPILED_FIELDS = tuple(
    (label, re.compile(rf"(?i)(?<!\w)(?:{keys}){FIELD_SEPARATOR}(?:{QUOTED_VALUE}|(?P<value>{value}))"))
    for label, keys, value in FIELDS
)
# A labelled passport can also use a space rather than a colon.
PASSPORT = re.compile(
    r"(?i)(?<!\w)(?:паспорт|passport|номер\s+документа)(?:\s+(?:number|no\.?))?\s+"
    r"(?P<value>(?=[\w-]*\d)[\w-]+(?:[ \t]+\d[\w-]*){0,3})"
)
AUTH = re.compile(
    r"""(?i)(?<![\w.-])(?:proxy-)?authorization["']?\s*:\s*["']?"""
    r"(?:bearer|basic)\s+(?P<value>[A-Za-z0-9._~+/-]+=*)"
)
TRUNCATED_KEY = re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----\r?\n(?:[A-Za-z0-9+/=]+(?:\r?\n|$))+")


def fields(text: str) -> list[Span]:
    found: list[Span] = []

    def add(start: int, end: int, label: Label, reason: str, score: float = 0.9, *, trim: bool = True) -> None:
        while trim and end > start and text[end - 1].isspace():
            end -= 1
        if end > start:
            found.append(Span(start, end, label, score, "regex", reason))

    queries = iter(URL_QUERY.finditer(text))
    query = next(queries, None)
    pos = 0
    while field := CREDENTIAL_FIELD.search(text, pos):
        pos = start = field.end()
        while query is not None and query.end() < start:
            query = next(queries, None)
        end = len(text)
        if query is not None and query.start("parameters") <= start <= query.end():
            end = query.end()
            delimiter = QUERY_DELIMITER.search(text, start, end)
            if delimiter:
                end = delimiter.start()
        # Bound the value before matching: trimming a greedy match afterwards
        # would rescan the entire remaining query for every secret parameter.
        match = CREDENTIAL_VALUE.match(text, start, end)
        if match is None:
            continue
        pos = match.end()
        group = next(name for name in ("double", "single", "bare", "truncated") if match.group(name) is not None)
        start, end = match.span(group)
        value = text[start:end]
        if not value or (group == "bare" and (value.lower() in EMPTY_VALUES or REFERENCE.match(text, start))):
            continue
        if re.fullmatch(r"<[^>]+>|\[[A-Z_]+\]", value):
            continue
        add(start, end, Label.SECRET, "credential field", trim=group == "bare")
    for label, pattern in COMPILED_FIELDS:
        for match in pattern.finditer(text):
            group = next(name for name in ("double", "single", "value") if match.group(name) is not None)
            value = match.group(group)
            if label is Label.GOV_ID and not any(c.isdecimal() for c in value):
                continue
            add(match.start(group), match.end(group), label, "explicit identifier field", trim=group == "value")
    for match in PASSPORT.finditer(text):
        score = 0.6 if "документ" in match.group().lower() else 0.9
        add(match.start("value"), match.end("value"), Label.GOV_ID, "labelled passport", score)
    for match in AUTH.finditer(text):
        add(match.start("value"), match.end("value"), Label.SECRET, "authorization")
    for match in TRUNCATED_KEY.finditer(text):
        add(match.start(), match.end(), Label.SECRET, "private key body")
    return found
