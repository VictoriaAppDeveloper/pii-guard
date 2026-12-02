"""Regression coverage for normalization, exact spans and explicit field parsing."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest

from pii_guard.config import Settings
from pii_guard.detectors.normalization import normalize
from pii_guard.detectors.regex import RegexDetector
from pii_guard.documents.tables import column_hints
from pii_guard.engine.pipeline import Pipeline
from pii_guard.evaluation import evaluate, load_cases
from pii_guard.service import mask_text
from pii_guard.types import Label, Span
from pii_guard.vault import Vault


@pytest.mark.parametrize(
    ("text", "value", "label"),
    [
        ('password="two words !"; enabled=true', "two words !", Label.SECRET),
        ("pwd='a\\'b'; enabled=true", "a\\'b", Label.SECRET),
        ('password="null"', "null", Label.SECRET),
        ('password="config.password"', "config.password", Label.SECRET),
        ("pwd=x!; enabled=true", "x!", Label.SECRET),
        ('pwd=" trailing spaces  "; enabled=true', " trailing spaces  ", Label.SECRET),
        ('password="Truncated value\nnext=line', "Truncated value", Label.SECRET),
        ("refresh_token=FakeRefresh99; secure=true", "FakeRefresh99", Label.SECRET),
        ('{"Authorization": "Basic ZmFrZTpmaWN0aW9uYWw="}', "ZmFrZTpmaWN0aW9uYWw=", Label.SECRET),
        ('{"authorization": "Bearer short-test"}', "short-test", Label.SECRET),
        ('"Proxy-Authorization": "Basic ZmFrZTpmaWN0aW9uYWw="', "ZmFrZTpmaWN0aW9uYWw=", Label.SECRET),
        (
            "https://example.invalid/callback?token=FictionalToken&state=keep",
            "FictionalToken",
            Label.SECRET,
        ),
        ("https://example.invalid/?token=FictionalToken#section", "FictionalToken", Label.SECRET),
        ("password=Fictional&Suffix; enabled=true", "Fictional&Suffix", Label.SECRET),
        ("password=Fictional&state=keep; enabled=true", "Fictional&state=keep", Label.SECRET),
        (
            "password=https://example.invalid/?token=Fake&state=keep",
            "https://example.invalid/?token=Fake&state=keep",
            Label.SECRET,
        ),
        ("password=Fictional#Suffix; enabled=true", "Fictional#Suffix", Label.SECRET),
        (
            "https://example.invalid/?state=ok#password=Fictional&Suffix",
            "Fictional&Suffix",
            Label.SECRET,
        ),
        (
            "https://example.invalid/#section?password=Fictional&Suffix",
            "Fictional&Suffix",
            Label.SECRET,
        ),
        ("Cookie: sessionid=FakeSession123; theme=dark", "FakeSession123", Label.SECRET),
        ("OTP: 654321 expires soon", "654321", Label.SECRET),
        ("паспорт: AB7654321 нужен завтра", "AB7654321", Label.GOV_ID),
        ("паспорт: 99 42 98765O нужен завтра", "99 42 98765O", Label.GOV_ID),
        ("CPF: 123.456.789-00 is private", "123.456.789-00", Label.GOV_ID),
        ("MAC address: 02:11:22:33:44:55 connected", "02:11:22:33:44:55", Label.OTHER),
        ("IBAN de89370400440532013000 EUR", "de89370400440532013000", Label.FINANCIAL),
        (
            "IBAN DE89\u202f3704\u202f0044\u202f0532\u202f0130\u202f00 EUR",
            "DE89\u202f3704\u202f0044\u202f0532\u202f0130\u202f00",
            Label.FINANCIAL,
        ),
        ("email: d'test@example.net, thanks", "d'test@example.net", Label.EMAIL),
        ('email: "two words"@example.net, thanks', '"two words"@example.net', Label.EMAIL),
        ("email: audit@xn--e1afmkfd.xn--p1ai", "audit@xn--e1afmkfd.xn--p1ai", Label.EMAIL),
        ("email: cafe\u0301@example.org", "cafe\u0301@example.org", Label.EMAIL),
        ("email: te\u200bst@example.org", "te\u200bst@example.org", Label.EMAIL),
        ("email: test&#64;example.org", "test&#64;example.org", Label.EMAIL),
        (r"email: test\u0040example.org", r"test\u0040example.org", Label.EMAIL),
        ("email: test%40example.org", "test%40example.org", Label.EMAIL),
        ("email: test (at) example (dot) org", "test (at) example (dot) org", Label.EMAIL),
        ("phone: ＋１ ２０２–５５５–０１９８ ext. 12", "＋１ ２０２–５５５–０１９８ ext. 12", Label.PHONE),
        ("IP: [2001:db8::42] port 80", "2001:db8::42", Label.IP),
        ("IP:2001:db8::42", "2001:db8::42", Label.IP),
        ("IP:2001:db8::42. Next sentence.", "2001:db8::42", Label.IP),
        ("Peer 2001:db8::42. Next sentence.", "2001:db8::42", Label.IP),
        ('{"source":"2001:db8::42"}', "2001:db8::42", Label.IP),
        ("remote_addr=::ffff:192.0.2.42", "::ffff:192.0.2.42", Label.IP),
        ("IP: [::ffff:192.0.2.1] port 80", "::ffff:192.0.2.1", Label.IP),
        ('diagnosis: "Synthetic syndrome"; next=ok', "Synthetic syndrome", Label.OTHER),
        (r"path: C:\Users\Fake Person\x.txt", "Fake Person", Label.USERNAME),
    ],
)
def test_exact_original_spans_and_roundtrip(text: str, value: str, label: Label) -> None:
    pipeline = Pipeline(Settings())
    spans = RegexDetector().detect(text)
    assert any(text[s.start : s.end] == value and s.label == label for s in spans)
    vault = Vault()
    result = mask_text(pipeline, vault, text)
    assert value not in result.text
    assert vault.unmask(result.text) == text
    # Any finding that covers this value must not swallow the following prose.
    start = text.index(value)
    for f in result.findings:
        if f.start <= start < f.end:
            assert f.end == start + len(value)


@pytest.mark.parametrize(
    "text",
    [
        'password = os.environ["PASSWORD"]',
        "password = config.password",
        "password=${PASSWORD}",
        'password="<PASSWORD>"',
        "password=None; token=null; api_key=false",
        "not_a_password=public_setting",
        "version 10.20.30.40",
        "SKU 123-45-6789",
        "Counter 0000000000",
        "https://example.invalid/docs?limit=100",
        "https://example.invalid/?token=#section",
        "https://example.invalid/?state=keep&token=#section",
        "https://example.invalid/?token=&state=keep#section",
        "Passport: please provide a document",
        "The password must be sufficiently long.",
        "Basic arithmetic and bearer shares are public topics.",
        'not_authorization: "Basic ZmFrZTpmaWN0aW9uYWw="',
        "IP:2001:db8::invalid",
        "IP:2001:db8::42.invalid",
        "IP:2001:db8::42.aZ",
        "IP:2001:db8::42%eth0%junk",
        "Peer 2001:db8::42.invalid",
        "Peer 2001:db8::42%eth0%junk",
        "IP:127.0.0.1",
        "IP:::1",
    ],
)
def test_non_secret_context_stays_readable(text: str) -> None:
    result = mask_text(Pipeline(Settings()), Vault(), text)
    assert result.text == text


def test_encoded_blob_masks_whole_encoding() -> None:
    value = base64.b64encode(b"Contact: synthetic.holdout@example.org").decode()
    result = mask_text(Pipeline(Settings()), Vault(), f"payload={value}; next=ok")
    assert value not in result.text
    assert result.text.endswith("; next=ok")


def test_adjacent_ibans_are_both_masked_without_currency() -> None:
    values = ("DE89370400440532013000", "GB29NWBK60161331926819")
    result = mask_text(Pipeline(Settings()), Vault(), " ".join(values) + " EUR")
    assert all(value not in result.text for value in values)
    assert result.text.endswith(" EUR")


def test_query_secrets_keep_other_parameters_and_roundtrip() -> None:
    text = "https://example.invalid/?token=FictionalToken&state=keep&api_key=FakeKey%2B99#section"
    vault = Vault()
    result = mask_text(Pipeline(Settings()), vault, text)
    assert "FictionalToken" not in result.text and "FakeKey%2B99" not in result.text
    assert "&state=keep&api_key=" in result.text
    assert result.text.endswith("#section")
    assert vault.unmask(result.text) == text


def test_query_boundaries_do_not_affect_later_passwords() -> None:
    text = (
        "https://example.invalid/?token=FirstFake&keep=1 "
        "password=Outside&Suffix "
        "https://example.invalid/?token=&keep=2&token=SecondFake#section"
    )
    vault = Vault()
    result = mask_text(Pipeline(Settings()), vault, text)
    for value in ("FirstFake", "Outside&Suffix", "SecondFake"):
        assert value not in result.text
    for keep in ("&keep=1 ", "?token=&keep=2&token=", "#section"):
        assert keep in result.text
    assert vault.unmask(result.text) == text


def test_normalized_offsets_after_expansion_and_deleted_characters() -> None:
    text = "ﬀ prefix\u200b ＡＢＣ e\u0301"
    view = normalize(text)
    for value, expected in (("ff", "ﬀ"), ("ABC", "ＡＢＣ"), ("é", "e\u0301")):
        start = view.text.index(value)
        span = view.restore(Span(start, start + len(value), Label.OTHER, 1, "test"))
        assert text[span.start : span.end] == expected


def test_product_names_do_not_override_cell_detection() -> None:
    hints = column_hints(["Product name", "filename", "Full name", "Password"])
    assert 0 not in hints and 1 not in hints
    assert hints[2][0] is Label.PERSON and hints[3][0] is Label.SECRET


def test_structured_audit_groups_do_not_need_llm() -> None:
    cases = load_cases(Path(__file__).parents[1] / "examples/eval/adversarial.jsonl")
    groups = {
        "documents",
        "document-variants",
        "document-edges",
        "additional-documents",
        "contacts",
        "secrets",
        "digital",
        "encoded",
    }
    selected = [case for case in cases if case.id.split("/")[0] in groups]
    report = evaluate(Pipeline(Settings()), selected)
    assert not report.leaks
    assert not report.overmasked
