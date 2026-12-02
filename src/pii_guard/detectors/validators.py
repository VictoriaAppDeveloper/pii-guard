"""Checksum validators that turn a regex match into a high-confidence hit."""

from __future__ import annotations

import ipaddress
import re
from datetime import date

INN10_WEIGHTS = (2, 4, 10, 3, 5, 9, 4, 6, 8)
INN11_WEIGHTS = (7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
INN12_WEIGHTS = (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
SNILS_CHECKSUM_FROM = 1_001_998  # numbers up to 001-001-998 carry no checksum
IBAN_MOD = 97


def digits(value: str) -> str:
    return "".join(ch for ch in value if ch.isdigit())


def luhn(value: str) -> bool:
    """Payment card check (ISO/IEC 7812)."""
    nums = [int(ch) for ch in digits(value)]
    if not 13 <= len(nums) <= 19 or len(set(nums)) == 1:
        return False
    total = 0
    for i, n in enumerate(reversed(nums)):
        if i % 2 == 1:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
    return total % 10 == 0


def ocr_card(value: str) -> bool:
    """Accept a labelled card with common OCR substitutions only if Luhn agrees."""
    return luhn(value.translate(str.maketrans("OoIilL", "001111")))


def iban(value: str) -> bool:
    """IBAN mod-97 check (ISO 13616)."""
    compact = "".join(value.split()).upper()
    if not re.fullmatch(r"[A-Z]{2}[0-9]{2}[A-Z0-9]{11,30}", compact):
        return False
    rearranged = compact[4:] + compact[:4]
    numeric = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(numeric) % IBAN_MOD == 1


def _inn_digit(nums: list[int], weights: tuple[int, ...]) -> int:
    return sum(n * w for n, w in zip(nums, weights, strict=False)) % 11 % 10


def ru_inn(value: str) -> bool:
    """Russian taxpayer number (INN), 10 or 12 digits."""
    nums = [int(ch) for ch in digits(value)]
    if len(set(nums)) <= 1:
        return False
    if len(nums) == 10:
        return _inn_digit(nums, INN10_WEIGHTS) == nums[9]
    if len(nums) == 12:
        return _inn_digit(nums, INN11_WEIGHTS) == nums[10] and _inn_digit(nums, INN12_WEIGHTS) == nums[11]
    return False


def ru_snils(value: str) -> bool:
    """Russian insurance number (SNILS), 11 digits."""
    raw = digits(value)
    if len(raw) != 11 or int(raw[:9]) <= SNILS_CHECKSUM_FROM:
        return False
    total = sum(int(ch) * (9 - i) for i, ch in enumerate(raw[:9]))
    if total > 101:
        total %= 101
    expected = 0 if total in (100, 101) else total
    return expected == int(raw[9:])


def ip_address(value: str) -> bool:
    """Valid IPv4/IPv6 that is not loopback/unspecified (those identify nobody)."""
    try:
        addr = ipaddress.ip_address(value)
    except ValueError:
        return False
    return not (addr.is_loopback or addr.is_unspecified)


def public_ip(value: str) -> bool:
    try:
        return ipaddress.ip_address(value).is_global
    except ValueError:
        return False


PESEL_WEIGHTS = (1, 3, 7, 9, 1, 3, 7, 9, 1, 3)
DNI_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE"
NIE_PREFIX = {"X": "0", "Y": "1", "Z": "2"}
NIR_MOD = 97
STEUER_ID_LENGTH = 11
CF_ODD_VALUES = (1, 0, 5, 7, 9, 13, 15, 17, 19, 21, 2, 4, 18, 20, 11, 3, 6, 8, 12, 14, 10, 16, 22, 25, 24, 23)
CF_ODD = {
    **dict(zip("0123456789", CF_ODD_VALUES, strict=False)),  # digits reuse the first ten values
    **dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", CF_ODD_VALUES, strict=True)),
}
SSN_RESERVED_AREAS = ("000", "666")
NINO_BAD_PREFIXES = ("BG", "GB", "NK", "KN", "TN", "NT", "ZZ")


def pl_pesel(value: str) -> bool:
    """Polish national number (PESEL), 11 digits with a weighted checksum and a real month."""
    raw = digits(value)
    if len(raw) != 11:
        return False
    month_code = int(raw[2:4])
    century = {0: 1900, 1: 2000, 2: 2100, 3: 2200, 4: 1800}.get(month_code // 20)
    if century is None:
        return False
    try:
        date(century + int(raw[:2]), month_code % 20, int(raw[4:6]))
    except ValueError:
        return False
    total = sum(int(ch) * w for ch, w in zip(raw, PESEL_WEIGHTS, strict=False))
    return (10 - total % 10) % 10 == int(raw[10])


def es_dni(value: str) -> bool:
    """Spanish DNI (8 digits) or NIE (X/Y/Z + 7 digits) with the control letter."""
    compact = value.replace(" ", "").replace("-", "").upper()
    if len(compact) != 9 or not compact[-1].isalpha():
        return False
    body = NIE_PREFIX.get(compact[0], compact[0]) + compact[1:-1]
    return body.isdigit() and DNI_LETTERS[int(body) % 23] == compact[-1]


def it_codice_fiscale(value: str) -> bool:
    """Italian codice fiscale: 15 characters plus a check letter."""
    code = value.replace(" ", "").upper()
    if not re.fullmatch(r"[A-Z0-9]{16}", code):
        return False
    total = 0
    for i, ch in enumerate(code[:15]):
        if i % 2 == 0:  # positions are 1-based in the specification, so index 0 is "odd"
            total += CF_ODD[ch]
        else:
            total += int(ch) if ch.isdigit() else ord(ch) - ord("A")
    return chr(ord("A") + total % 26) == code[15]


def de_steuer_id(value: str) -> bool:
    """German tax ID (IdNr): 11 digits, ISO 7064 MOD 11,10, no leading zero."""
    raw = digits(value)
    if len(raw) != STEUER_ID_LENGTH or raw[0] == "0":
        return False
    product = 10
    for ch in raw[:10]:
        total = (int(ch) + product) % 10 or 10
        product = total * 2 % 11
    check = 11 - product
    return (0 if check == 10 else check) == int(raw[10])


def fr_nir(value: str) -> bool:
    """French social security number (NIR): 13 digits plus a 2-digit key (Corsica 2A/2B)."""
    compact = value.replace(" ", "").upper()
    if len(compact) != 15 or compact[0] not in "12":
        return False
    body = compact[:13].replace("2A", "19").replace("2B", "18")
    if not (body.isdigit() and compact[13:].isdigit()):
        return False
    return NIR_MOD - int(body) % NIR_MOD == int(compact[13:])


def us_ssn(value: str) -> bool:
    """US SSN `AAA-GG-SSSS` without the ranges the SSA never issues."""
    raw = digits(value)
    if len(raw) != 9:
        return False
    area, group, serial = raw[:3], raw[3:5], raw[5:]
    return not (area in SSN_RESERVED_AREAS or area[0] == "9" or group == "00" or serial == "0000")


def uk_nino(value: str) -> bool:
    """UK National Insurance number: prefix pairs that HMRC never allocates are rejected."""
    return value.replace(" ", "").upper()[:2] not in NINO_BAD_PREFIXES
