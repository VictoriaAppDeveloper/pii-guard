"""Locate model-quoted fragments that are not verbatim in the text.

Models sometimes transliterate (Мария → Maria), change case or reformat numbers. Such a
quote still points at real PII, so dropping it would leak; masking whatever looks
similar would distort the text. The rules here are deliberately strict, and callers
send approximate matches to review instead of masking them silently.
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

TOKEN_RE = re.compile(r"\w+")
TOKEN_RATIO = 0.85  # per-token similarity after folding both sides to Latin ASCII
MIN_ANCHOR_LENGTH = 4  # at least one token this long, so "de"/"van" alone never match
MAX_GAP = 3  # characters allowed between consecutive tokens (", " or " - ")
MAX_ENDING = 3  # letters after the common stem (Ивановa → Ивановой, Jan → Janem)
MIN_STEM = 3
MIN_DIGITS = 6
MAX_LETTERS_IN_NUMBER = 2

CYRILLIC = {
    "а": "a", "б": "b", "в": "v", "г": "g", "ґ": "g", "д": "d", "е": "e", "ё": "e", "є": "ye",
    "ж": "zh", "з": "z", "и": "i", "і": "i", "ї": "yi", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh",
    "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch", "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu",
    "я": "ya",
}  # fmt: skip


def fold(value: str) -> str:
    """Case-folded Latin ASCII: Cyrillic is transliterated, diacritics are stripped."""
    out: list[str] = []
    for ch in value.casefold():
        if ch in CYRILLIC:
            out.append(CYRILLIC[ch])
            continue
        decomposed = unicodedata.normalize("NFKD", ch)
        out.append("".join(c for c in decomposed if not unicodedata.combining(c)))
    return "".join(out)


def expand_to_words(text: str, start: int, end: int) -> tuple[int, int]:
    """Grow a match that cuts a word ("Петров" inside "Петрова") to the whole word."""
    if start < end and text[start].isalpha():
        while start > 0 and text[start - 1].isalpha():
            start -= 1
    if start < end and text[end - 1].isalpha():
        while end < len(text) and text[end].isalpha():
            end += 1
    return start, end


def _same_stem(a: str, b: str) -> bool:
    """Differs only by an inflected ending: models often quote names in nominative case."""
    shorter = min(len(a), len(b))
    common = 0
    while common < shorter and a[common] == b[common]:
        common += 1
    return common >= MIN_STEM and len(a) - common <= MAX_ENDING and len(b) - common <= MAX_ENDING


def _similar(a: str, b: str, inflect: bool) -> bool:
    if inflect and _same_stem(a, b):
        return True
    if len(a) < MIN_ANCHOR_LENGTH or len(b) < MIN_ANCHOR_LENGTH:
        return a == b
    return SequenceMatcher(None, a, b).ratio() >= TOKEN_RATIO


def _locate_tokens(text: str, fragment: str) -> list[tuple[int, int]]:
    wanted = [fold(t) for t in TOKEN_RE.findall(fragment)]
    if not wanted or max(len(t) for t in wanted) < MIN_ANCHOR_LENGTH:
        return []
    tokens = [(m.start(), m.end(), fold(m.group())) for m in TOKEN_RE.finditer(text)]
    found: list[tuple[int, int]] = []
    for i in range(len(tokens) - len(wanted) + 1):
        window = tokens[i : i + len(wanted)]
        gaps_ok = all(window[k + 1][0] - window[k][1] <= MAX_GAP for k in range(len(window) - 1))
        # Endings may differ only in multi-word quotes ("Ольга Петровна"), where every
        # word has to agree; a lone word must match on similarity alone.
        inflect = len(wanted) > 1
        if gaps_ok and all(_similar(w, t[2], inflect) for w, t in zip(wanted, window, strict=True)):
            found.append((window[0][0], window[-1][1]))
    return found


def _locate_digits(text: str, fragment: str) -> list[tuple[int, int]]:
    """Same digit sequence, any formatting: "+7 912 3456789" matches "+7 (912) 345-67-89"."""
    needle = "".join(ch for ch in fragment if ch.isdigit())
    positions = [i for i, ch in enumerate(text) if ch.isdigit()]
    haystack = "".join(text[i] for i in positions)
    found: list[tuple[int, int]] = []
    pos = haystack.find(needle)
    while pos != -1:
        start, end = positions[pos], positions[pos + len(needle) - 1] + 1
        before_ok = pos == 0 or positions[pos - 1] < start - MAX_GAP
        after_ok = pos + len(needle) == len(positions) or positions[pos + len(needle)] > end + MAX_GAP
        if before_ok and after_ok:  # not a piece of a longer number
            if start > 0 and text[start - 1] == "+":
                start -= 1
            found.append((start, end))
        pos = haystack.find(needle, pos + 1)
    return found


def locate_approx(text: str, fragment: str) -> list[tuple[int, int]]:
    """Approximate positions of `fragment`; empty when nothing is convincingly similar."""
    digits = sum(ch.isdigit() for ch in fragment)
    letters = sum(ch.isalpha() for ch in fragment)
    if digits >= MIN_DIGITS and letters <= MAX_LETTERS_IN_NUMBER:
        return _locate_digits(text, fragment)
    return _locate_tokens(text, fragment)
