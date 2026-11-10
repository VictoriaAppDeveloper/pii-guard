"""Checksum validators that turn a regex match into a high-confidence hit."""

from __future__ import annotations

import ipaddress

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


def iban(value: str) -> bool:
    """IBAN mod-97 check (ISO 13616)."""
    compact = value.replace(" ", "").upper()
    if not 15 <= len(compact) <= 34:
        return False
    rearranged = compact[4:] + compact[:4]
    numeric = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(numeric) % IBAN_MOD == 1


def _inn_digit(nums: list[int], weights: tuple[int, ...]) -> int:
    return sum(n * w for n, w in zip(nums, weights, strict=False)) % 11 % 10


def ru_inn(value: str) -> bool:
    """Russian taxpayer number (INN), 10 or 12 digits."""
    nums = [int(ch) for ch in digits(value)]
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
