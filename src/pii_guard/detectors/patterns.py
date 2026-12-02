"""Regex pattern table: structured identifiers, secrets and identifying paths."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from pii_guard.detectors import validators as v
from pii_guard.types import Label

CERTAIN = 0.98
STRONG = 0.9
LIKELY = 0.8
DOUBTFUL = 0.5


@dataclass(frozen=True, slots=True)
class Pattern:
    """A regex rule.

    `group` selects the part to mask (0 = whole match). When `validator` fails the
    match is dropped. `context` keywords found just before the match raise the score
    to `context_score` (e.g. a bare 10-digit number right after "ИНН").
    """

    name: str
    regex: re.Pattern[str]
    label: Label
    score: float
    group: int = 0
    validator: Callable[[str], bool] | None = None
    context: tuple[str, ...] = ()
    context_score: float = 0.0


def _re(pattern: str, flags: int = 0) -> re.Pattern[str]:
    return re.compile(pattern, flags)


PATTERNS: tuple[Pattern, ...] = (
    Pattern(
        "email",
        _re(
            r"""(?<![\w.+-])(?:"(?:\\.|[^"\r\n])+"|[\w.!#$%&'*+/=?^`{|}~-]+)@"""
            r"(?:[\w-]+\.)+(?:xn--[A-Za-z0-9-]+|[^\W\d_]{2,})(?![\w-])",
            re.I,
        ),
        Label.EMAIL,
        CERTAIN,
    ),
    Pattern("card", _re(r"(?<!\d)(?:\d[\s-]?){12,18}\d(?!\d)"), Label.FINANCIAL, 0.95, validator=v.luhn),
    Pattern(
        "obfuscated_email",
        _re(r"(?i)(?<!\w)[\w.+-]+\s*[\[(]at[\])]\s*[\w-]+(?:\s*[\[(]dot[\])]\s*[\w-]+)+"),
        Label.EMAIL,
        STRONG,
    ),
    Pattern(
        "ocr_card",
        _re(r"(?i)\b(?:card|карта)\s*[:=]?\s*((?:[0-9OIl][ -]?){12,18}[0-9OIl])(?!\w)"),
        Label.FINANCIAL,
        DOUBTFUL,
        group=1,
        validator=v.ocr_card,
    ),
    Pattern(
        "ru_inn",
        _re(r"(?<!\d)(?:\d{10}|\d{12})(?!\d)"),
        Label.GOV_ID,
        DOUBTFUL,
        validator=v.ru_inn,
        context=("инн", "inn", "taxpayer"),
        context_score=0.95,
    ),
    Pattern("ru_snils", _re(r"(?<!\d)\d{3}-\d{3}-\d{3}[ -]\d{2}(?!\d)"), Label.GOV_ID, 0.95, validator=v.ru_snils),
    Pattern(
        "ru_snils_plain",
        _re(r"(?<!\d)\d{11}(?!\d)"),
        Label.GOV_ID,
        DOUBTFUL * 0.8,
        validator=v.ru_snils,
        context=("снилс", "snils"),
        context_score=0.95,
    ),
    Pattern(
        "passport",
        _re(r"(?<![\w])[A-Z]{0,2}\d{2}\s?\d{2}\s?\d{5,6}(?!\w)", re.I),
        Label.GOV_ID,
        0.0,
        context=("паспорт", "passport", "pass no", "reisepass", "passeport"),
        context_score=STRONG,
    ),
    Pattern(
        "ru_passport_series",
        _re(r"(?i)\bсери[яи]\s*\d{2} ?\d{2}\s*(?:№|номер|n)?\s*\d{6}(?!\d)"),
        Label.GOV_ID,
        STRONG,
    ),
    Pattern(
        "ru_driver_licence",
        _re(r"(?<![\w])\d{2}\s?\d{2}\s?\d{6}(?!\w)"),
        Label.GOV_ID,
        0.0,
        context=("водительск", "вод. удост", "driver licen", "driving licen"),
        context_score=STRONG,
    ),
    # Foreign national identifiers: a checksum or a strict format, never a bare digit run.
    Pattern(
        "pl_pesel",
        _re(r"(?<!\d)\d{11}(?!\d)"),
        Label.GOV_ID,
        DOUBTFUL * 0.8,
        validator=v.pl_pesel,
        context=("pesel",),
        context_score=0.95,
    ),
    Pattern(
        "de_steuer_id",
        _re(r"(?<![\d])\d{2} ?\d{3} ?\d{3} ?\d{3}(?!\d)"),
        Label.GOV_ID,
        DOUBTFUL * 0.8,
        validator=v.de_steuer_id,
        context=("steuer", "idnr", "tax id", "tax-id", "tin"),
        context_score=0.95,
    ),
    Pattern(
        "pl_pesel_spaced",
        _re(r"(?<!\d)\d{6} \d{5}(?!\d)"),
        Label.GOV_ID,
        0.0,
        validator=v.pl_pesel,
        context=("pesel",),
        context_score=0.95,
    ),
    Pattern(
        "us_ssn_context",
        _re(r"(?<!\d)\d{3} ?\d{2} ?\d{4}(?!\d)"),
        Label.GOV_ID,
        0.0,
        validator=v.us_ssn,
        context=("ssn", "social security", "social security number"),
        context_score=0.95,
    ),
    Pattern(
        "es_dni", _re(r"(?<![\w])(?:\d{8}|[XYZxyz]\d{7})[ -]?[A-Za-z](?!\w)"), Label.GOV_ID, STRONG, validator=v.es_dni
    ),
    Pattern(
        "it_codice_fiscale",
        _re(r"(?<!\w)[A-Z]{6}[0-9LMNPQRSTUV]{2}[A-Z][0-9LMNPQRSTUV]{2}[A-Z][0-9LMNPQRSTUV]{3}[A-Z](?!\w)", re.I),
        Label.GOV_ID,
        0.95,
        validator=v.it_codice_fiscale,
    ),
    Pattern(
        "fr_nir",
        _re(r"(?<!\d)[12] ?\d{2} ?\d{2} ?(?:\d{2}|2[AB]) ?\d{3} ?\d{3} ?\d{2}(?!\d)", re.I),
        Label.GOV_ID,
        0.95,
        validator=v.fr_nir,
    ),
    Pattern(
        "us_ssn",
        _re(r"(?<![\d-])\d{3}-\d{2}-\d{4}(?![\d-])"),
        Label.GOV_ID,
        0.75,
        validator=v.us_ssn,
        context=("ssn", "social security"),
        context_score=0.95,
    ),
    Pattern(
        "uk_nino",
        _re(r"(?<![\w])[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z] ?\d{2} ?\d{2} ?\d{2} ?[A-D](?!\w)", re.I),
        Label.GOV_ID,
        0.8,
        validator=v.uk_nino,
        context=("national insurance", "nino", "ni number"),
        context_score=0.95,
    ),
    Pattern("ipv4", _re(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"), Label.IP, LIKELY, validator=v.public_ip),
    Pattern(
        "ipv4_private", _re(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"), Label.IP, DOUBTFUL, validator=v.ip_address
    ),
    Pattern(
        "ipv6",
        _re(
            r"(?<![\w:.])(?=[0-9a-fA-F:.]*:)[0-9a-fA-F:.]+[0-9a-fA-F:](?:%[\w.-]+)?"
            r"(?![\w:%]|\.[\w.%:])"
        ),
        Label.IP,
        LIKELY,
        validator=v.ip_address,
    ),
    # The generic rule excludes a preceding colon to avoid matching a suffix
    # of a malformed address. Explicit fields also permit 'IP:2001:db8::42'.
    Pattern(
        "ipv6_field",
        _re(
            r"""(?i)(?<!\w)(?:ip(?:v6)?|peer|client(?:_ip)?|remote(?:_addr(?:ess)?)?|source|address)["']?"""
            r"""\s*[:=]\s*["']?([0-9a-f:.]+[0-9a-f:](?:%[\w.-]+)?)(?![\w:%]|\.[\w.%:])""",
        ),
        Label.IP,
        LIKELY,
        group=1,
        validator=v.ip_address,
    ),
    # Secrets and credentials.
    Pattern(
        "private_key",
        _re(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z ]*PRIVATE KEY-----"),
        Label.SECRET,
        1.0,
    ),
    Pattern("aws_key", _re(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), Label.SECRET, CERTAIN),
    Pattern("github_token", _re(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_\w{40,})\b"), Label.SECRET, CERTAIN),
    Pattern("slack_token", _re(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"), Label.SECRET, CERTAIN),
    Pattern("llm_key", _re(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}\b"), Label.SECRET, CERTAIN),
    Pattern("stripe_key", _re(r"\b[rsp]k_(?:live|test)_[A-Za-z0-9]{16,}\b"), Label.SECRET, CERTAIN),
    Pattern("jwt", _re(r"\beyJ[\w-]{8,}\.eyJ[\w-]{8,}\.[\w-]{8,}\b"), Label.SECRET, 0.95),
    Pattern("bearer", _re(r"(?i)\bbearer\s+([A-Za-z0-9._~+/-]{16,}=*)"), Label.SECRET, STRONG, group=1),
    Pattern("gitlab_token", _re(r"\bglpat-[A-Za-z0-9_-]{20,}\b"), Label.SECRET, CERTAIN),
    Pattern("google_key", _re(r"\bAIza[A-Za-z0-9_-]{30,}\b"), Label.SECRET, CERTAIN),
    Pattern("telegram_token", _re(r"\b\d{8,12}:[A-Za-z0-9_-]{30,}\b"), Label.SECRET, CERTAIN),
    Pattern("url_credentials", _re(r"://([^\s/:@]+:[^\s/@]+)@"), Label.SECRET, 0.95, group=1),
    # Paths that reveal an OS user name.
    Pattern("home_path", _re(r"/(?:home|Users)/([\w.-]+)"), Label.USERNAME, 0.75, group=1),
    Pattern(
        "profile_url",
        _re(r"https?://[^\s/]+/(?:users|u|profiles?)/([\w.-]+)"),
        Label.USERNAME,
        STRONG,
        group=1,
    ),
    Pattern(
        "win_home_path",
        _re(r"""(?i)[A-Z]:[/\\]Users[/\\]([^/\\\r\n"<>|]+?)(?=[/\\\r\n]|$)"""),
        Label.USERNAME,
        0.75,
        group=1,
    ),
)
