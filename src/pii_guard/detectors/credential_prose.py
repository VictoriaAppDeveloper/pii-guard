"""Conservative, local rules for explicit personal credential declarations."""

from __future__ import annotations

import re

from pii_guard.detectors.fields import EMPTY_VALUES, REFERENCE
from pii_guard.types import Label, Span

_SPACE = r"[^\S\r\n]"
_EN_KEY = rf"(?:password|passphrase|api{_SPACE}*key|access{_SPACE}*token)"
_RU_KEY = rf"(?:пароль|ключ{_SPACE}+API|токен{_SPACE}+доступа)"
_PL_KEY = rf"(?:hasło|haslo|klucz{_SPACE}+API|token{_SPACE}+dostępu)"
_PREFIX = re.compile(
    rf"(?i)(?<!\w)(?:(?:my|our){_SPACE}+{_EN_KEY}{_SPACE}+is|"
    rf"(?:мой|наш){_SPACE}+{_RU_KEY}{_SPACE}+(?:это|—)|"
    rf"(?:moje|nasze){_SPACE}+(?:hasło|haslo){_SPACE}+to|"
    rf"(?:mój|moj|nasz){_SPACE}+(?:klucz{_SPACE}+API|token{_SPACE}+dostępu){_SPACE}+to){_SPACE}+"
)
# Assignment separators also allow values without an intervening space.
_ASSIGNMENT = re.compile(rf"(?i)(?<![\w.]){_PL_KEY}{_SPACE}*[:=]{_SPACE}*")
_VALUE = re.compile(
    r""""(?P<double>(?:\\[^\r\n]|[^"\\\r\n])*)"|"""
    r"'(?P<single>(?:\\[^\r\n]|[^'\\\r\n])*)'|"
    r"«(?P<guillemet>(?:\\[^\r\n]|[^»\\\r\n])*)»|"
    r"“(?P<curly>(?:\\[^\r\n]|[^”\\\r\n])*)”|"
    r"„(?P<polish>(?:\\[^\r\n]|[^”\\\r\n])*)”|"
    r"""(?P<bare>[^\s"'«»“”„]+)|["'«“„](?P<truncated>[^\r\n]+)"""
)
_TOKENS = re.compile(r"""[^\s"'«»“”„]+""")
_SENTENCE_PUNCTUATION = ".,;:!?"
_OPEN_WRAPPERS = "([{"
_REPEAT_ENDINGS = _SENTENCE_PUNCTUATION + ")]}"
_PLACEHOLDER = re.compile(r"<[^>]+>|\[[A-Z_]+\]")
_CAMEL_CASE = re.compile(r"[a-zа-яąćęłńóśźż][A-ZА-ЯĄĆĘŁŃÓŚŹŻ]")


def _credential_like(value: str) -> bool:
    core = value.rstrip(_SENTENCE_PUNCTUATION)
    return len(core) >= 4 and (
        any(char.isdecimal() for char in core)
        or _CAMEL_CASE.search(core) is not None
        or (any(char.isalpha() for char in core) and any(not char.isalnum() for char in core))
    )


def _repeat_key(value: str) -> str:
    # Strip edge runs once, rather than trying every nesting depth. The actual
    # repeat span retains the entire token, including ambiguous secret symbols.
    return value.lstrip(_OPEN_WRAPPERS).rstrip(_REPEAT_ENDINGS)


class DeclaredCredentialDetector:
    """Detect declarations without models; retain punctuation that could be secret.

    Bare sentence punctuation may be overmasked intentionally. Its stripped form
    is used only to find standalone repeats, before outer overlap merging can
    discard the shorter candidate. Wrapped repeats may include their brackets
    and sentence punctuation in the mask. Two token scans avoid searching the
    document once per credential. Request-local collections are released after
    detection.
    """

    name = "regex"

    def detect(self, text: str) -> list[Span]:
        """Return SECRET spans for declared literals and standalone bare repeats."""
        spans: dict[tuple[int, int], Span] = {}
        repeated: set[str] = set()
        wrapped_repeats: set[str] = set()

        def add(start: int, end: int) -> None:
            spans[start, end] = Span(start, end, Label.SECRET, 0.95, self.name, "declared credential")

        for prefix in (_PREFIX, _ASSIGNMENT):
            position = 0
            while declaration := prefix.search(text, position):
                position = declaration.end()
                match = _VALUE.match(text, position)
                if match is None:
                    continue
                position = match.end()
                group = next(name for name, value in match.groupdict().items() if value is not None)
                start, end = match.span(group)
                value = match.group(group)
                if not value or _PLACEHOLDER.fullmatch(value):
                    continue
                if group == "bare":
                    canonical = value.rstrip(_SENTENCE_PUNCTUATION)
                    if canonical.lower() in EMPTY_VALUES or REFERENCE.match(canonical) or not _credential_like(value):
                        continue
                    repeated.update((value, canonical))
                    if key := _repeat_key(value):
                        wrapped_repeats.add(key)
                add(start, end)

        if repeated:
            for token in _TOKENS.finditer(text):
                value = token.group()
                if value in repeated:
                    add(token.start(), token.end())
                canonical = value.rstrip(_SENTENCE_PUNCTUATION)
                if canonical in repeated and canonical != value:
                    add(token.start(), token.start() + len(canonical))
                if _repeat_key(value) in wrapped_repeats:
                    add(token.start(), token.end())
        return list(spans.values())
