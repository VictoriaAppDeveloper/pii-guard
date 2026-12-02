from __future__ import annotations

import pytest

from pii_guard.config import Settings
from pii_guard.detectors.credential_prose import DeclaredCredentialDetector
from pii_guard.engine.lists import TermLists
from pii_guard.engine.pipeline import Pipeline
from pii_guard.types import Decision, Label


@pytest.mark.parametrize(
    ("prefix", "value"),
    [
        ("My password is", "Tundra8Raven"),
        ("Our passphrase is", "CopperMeadow"),
        ("My API key is", "q7p4k9x2"),
        ("our access token is", "novel+token"),
        ("my APIkey is", "Sable3Cloud"),
        ("Мой пароль это", "Берег4Туман"),
        ("Наш ключ API —", "Tranquil_Sea"),
        ("мой токен доступа это", "g82v47z6"),
        ("Moje hasło to", "Cedar6Lantern93Glass"),
        ("Nasze haslo to", "Larch7Comet"),
        ("Mój klucz API to", "h6b3j8w9"),
        ("Moj token dostępu to", "Moon5Pine"),
        ("Nasz klucz API to", "Ridge9Clover"),
        ("Nasz token dostępu to", "Meadow2Flint"),
    ],
)
def test_personal_declarations(prefix: str, value: str) -> None:
    text = f"{prefix} {value}."
    spans = DeclaredCredentialDetector().detect(text)
    assert any(text[span.start : span.end] == value + "." for span in spans)
    assert all(span.label is Label.SECRET and span.score == 0.95 for span in spans)
    assert all(span.source == "regex" and span.reason == "declared credential" for span in spans)


@pytest.mark.parametrize("key", ["hasło", "haslo", "klucz API", "token dostępu"])
@pytest.mark.parametrize("separator", ["=", ":", " = ", " : "])
def test_polish_assignments(key: str, separator: str) -> None:
    text = f"{key}{separator}Dune4Marten"
    spans = DeclaredCredentialDetector().detect(text)
    assert [text[s.start : s.end] for s in spans] == ["Dune4Marten"]


@pytest.mark.parametrize("quotes", [('"', '"'), ("'", "'"), ("«", "»"), ("“", "”"), ("„", "”")])
def test_quoted_literals_allow_spaces_and_ordinary_words(quotes: tuple[str, str]) -> None:
    opening, closing = quotes
    text = f"Moje hasło to {opening}quiet silver field{closing}."
    spans = DeclaredCredentialDetector().detect(text)
    assert [text[s.start : s.end] for s in spans] == ["quiet silver field"]


@pytest.mark.parametrize(
    "text",
    [
        "A password is Saffron8Brook.",
        "Password is Willow4Ash.",
        "Hasło to Slogan7Example.",
        "Пароль это Coral5Leaf.",
        "My password is secure.",
        "Our password is long.",
        "My password is forgotten!",
        "Moje hasło to slogan.",
        "Мой пароль это длинный.",
        "My password is null.",
        "My password is <SECRET_VALUE>.",
        "My password is [PASSWORD].",
        'My password is os.getenv("ACCESS_KEY").',
        "My password is process.env.ACCESS_KEY.",
        "My password is config.password4.",
        "My password is ${ACCESS_KEY}.",
        "My password is\nQuartz5Hawk.",
        "Our\npassword is Fir2Owl.",
        "Мой пароль\r\nэто Sage9Pond.",
        "Moje hasło to. River8Spruce.",
        "My password is ab3.",
        "their password is Reed7Fox.",
        "my.password is Amber9Star.",
    ],
)
def test_non_credentials_and_cross_line_values_are_ignored(text: str) -> None:
    assert DeclaredCredentialDetector().detect(text) == []


def test_quoted_code_reference_is_a_literal() -> None:
    text = 'My password is "config.password4".'
    spans = DeclaredCredentialDetector().detect(text)
    assert [text[s.start : s.end] for s in spans] == ["config.password4"]


@pytest.mark.parametrize("quotes", [('"', '"'), ("'", "'"), ("«", "»"), ("“", "”"), ("„", "”")])
def test_escaped_closing_quotes_preserve_the_entire_literal(quotes: tuple[str, str]) -> None:
    opening, closing = quotes
    value = f"Fir1\\{closing}Hawk2"
    text = f"My password is {opening}{value}{closing}. public tail"
    spans = DeclaredCredentialDetector().detect(text)
    start = text.index(opening) + len(opening)
    assert [(s.start, s.end) for s in spans] == [(start, start + len(value))]
    assert text[spans[0].start : spans[0].end] == value


@pytest.mark.parametrize("opening", ['"', "'", "«", "“", "„"])
@pytest.mark.parametrize("ending", ["", "\npublic next line", "\rpublic next line", "\r\npublic next line"])
def test_unclosed_quotes_mask_remaining_line(opening: str, ending: str) -> None:
    value = "quiet copper creek"
    text = f"Moje hasło to {opening}{value}{ending}"
    spans = DeclaredCredentialDetector().detect(text)
    assert [text[s.start : s.end] for s in spans] == [value]


@pytest.mark.parametrize("quotes", [('"', '"'), ("'", "'"), ("«", "»"), ("“", "”"), ("„", "”")])
@pytest.mark.parametrize("newline", ["\n", "\r", "\r\n"])
def test_escaped_newlines_never_extend_quoted_values(quotes: tuple[str, str], newline: str) -> None:
    opening, closing = quotes
    value = "Pine2 valley\\"
    text = f"My password is {opening}{value}{newline}public tail{closing}"
    spans = DeclaredCredentialDetector().detect(text)
    assert [text[s.start : s.end] for s in spans] == [value]


@pytest.mark.parametrize("opening", ['"', "'", "«", "“", "„"])
def test_empty_unclosed_quotes_do_not_cross_newlines(opening: str) -> None:
    assert DeclaredCredentialDetector().detect(f"My password is {opening}\nFir2Hawk") == []


def test_bare_punctuation_is_never_trimmed_from_the_primary_literal() -> None:
    value = "Spruce5*{}&#,;."
    text = f"My password is {value}"
    assert any(text[s.start : s.end] == value for s in DeclaredCredentialDetector().detect(text))


def test_primary_punctuation_and_standalone_repeats_survive_pipeline() -> None:
    value = "Canyon7Poppy"
    text = f"Moje hasło to {value}. Again {value}; also {value}!"
    detector = DeclaredCredentialDetector()
    spans = detector.detect(text)
    assert any(text[s.start : s.end] == value + "." for s in spans)
    # The shorter primary overlap is merged away; standalone repeats must have
    # their own spans before propagation sees the punctuated primary literal.
    pipeline = Pipeline(Settings(cache_size=0), [detector], TermLists())
    findings = pipeline.analyze(text).findings
    for start in (text.index(value), text.index(value, text.index(value) + 1), text.rindex(value)):
        assert any(f.start <= start and f.end >= start + len(value) for f in findings)
    assert all(f.decision is Decision.MASK for f in findings)


def test_repeats_do_not_match_partial_identifiers_or_token_extensions() -> None:
    value = "Briar6Violet"
    extensions = [f"prefix{value}", f"{value}Suffix", f"{value}-tail", f"head_{value}"]
    text = f"My password is {value}. " + " ".join(extensions) + f" {value}"
    spans = DeclaredCredentialDetector().detect(text)
    for extended in extensions:
        start = text.index(extended)
        assert not any(s.start < start + len(extended) and start < s.end for s in spans)
    assert any(s.start == text.rindex(value) and s.end == len(text) for s in spans)


@pytest.mark.parametrize(
    "wrapper",
    ["({})", "[{}]", "{{{}}}", "([{{{}}}])?!", '({{["{}"]}}).', "«{}»", "„{}”", "“{}”"],
)
def test_pipeline_masks_wrapped_repeats_after_punctuated_primary(wrapper: str) -> None:
    value = "Briar6Violet"
    repeat = wrapper.format(value)
    text = f"My password is {value}. Repeat {repeat}"
    pipeline = Pipeline(Settings(cache_size=0), [DeclaredCredentialDetector()], TermLists())
    findings = pipeline.analyze(text).findings
    start = text.rindex(value)
    assert any(f.start <= start and f.end >= start + len(value) for f in findings)
    assert all(f.decision is Decision.MASK for f in findings)


@pytest.mark.parametrize(
    "value", ["Clover8!", "Frost3)", "Lake9]", "Hawk5}", "(Stone6)", "[Sage7]", "{Ash2}", "!Birch8?"]
)
def test_wrapped_repeat_mask_retains_secret_edge_symbols(value: str) -> None:
    text = f"My password is {value}. Repeat [({value})]!"
    detector = DeclaredCredentialDetector()
    primary = text.index(value)
    repeat = text.rindex(value)
    spans = detector.detect(text)
    assert any(s.start == primary and s.end == primary + len(value) + 1 for s in spans)
    findings = Pipeline(Settings(cache_size=0), [detector], TermLists()).analyze(text).findings
    assert any(f.start <= repeat and f.end >= repeat + len(value) for f in findings)


def test_repeats_before_the_declaration_keep_ambiguous_secret_punctuation() -> None:
    value = "Tamarack6?"
    text = f"Repeat ([{value}]); before declaration. My password is {value}. Again {value}"
    detector = DeclaredCredentialDetector()
    findings = Pipeline(Settings(cache_size=0), [detector], TermLists()).analyze(text).findings
    for start in (text.index(value), text.rindex(value)):
        assert any(f.start <= start and f.end >= start + len(value) for f in findings)


def test_wrapped_extensions_remain_outside_detector_matches() -> None:
    value = "Aspen4Delta"
    extensions = [f"({value}-tail)", f"[head_{value}]", f"{{{value}Suffix}}"]
    text = f"My password is {value}. " + " ".join(extensions)
    spans = DeclaredCredentialDetector().detect(text)
    for extended in extensions:
        start = text.index(extended)
        assert not any(s.start < start + len(extended) and start < s.end for s in spans)


def test_deep_wrappers_and_many_distinct_credentials() -> None:
    values = [f"Juniper{index}Lake" for index in range(60)]
    declarations = " ".join(f"My password is {value}." for value in values)
    repeats = " ".join("([{" * 256 + value + "}])" * 256 + "." for value in values)
    text = f"{declarations} {repeats}"
    spans = DeclaredCredentialDetector().detect(text)
    for value in values:
        start = text.rindex(value)
        assert any(s.start <= start and s.end >= start + len(value) for s in spans)


def test_no_state_is_retained_between_requests() -> None:
    detector = DeclaredCredentialDetector()
    assert detector.detect("My password is Birch7Delta.")
    assert detector.detect("Birch7Delta") == []
