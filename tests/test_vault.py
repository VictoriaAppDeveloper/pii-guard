from __future__ import annotations

import json
import stat
from pathlib import Path

from pii_guard.engine.cache import LruTtlCache
from pii_guard.engine.pipeline import Pipeline
from pii_guard.service import mask_text
from pii_guard.vault import StreamUnmasker, Vault

TEXT = 'Contact "jane.roe@example.org" or jane.roe@example.org, phone +44 20 7946 0958.'


def test_roundtrip_and_repeats(pipeline: Pipeline) -> None:
    vault = Vault()
    result = mask_text(pipeline, vault, TEXT)
    assert "jane.roe" not in result.text
    assert "7946" not in result.text
    assert result.text.count("[EMAIL_") == 2
    assert vault.unmask(result.text) == TEXT


def test_placeholders_stable_for_same_secret(pipeline: Pipeline) -> None:
    secret = b"k" * 32
    first = mask_text(pipeline, Vault(secret), TEXT).text
    second = mask_text(pipeline, Vault(secret), TEXT).text
    assert first == second
    assert first != mask_text(pipeline, Vault(), TEXT).text


def test_stream_unmasker_handles_split_placeholder(pipeline: Pipeline) -> None:
    vault = Vault()
    masked = mask_text(pipeline, vault, TEXT).text
    out = StreamUnmasker(vault)
    pieces = [masked[i : i + 3] for i in range(0, len(masked), 3)]
    assert "".join(out.feed(p) for p in pieces) + out.flush() == TEXT


def test_json_escape() -> None:
    vault = Vault()
    token = vault.placeholder('Say "hi"', "OTHER")
    restored = vault.unmask(json.dumps({"q": token}), json_escape=True)
    assert json.loads(restored) == {"q": 'Say "hi"'}


def test_save_load_private(tmp_path: Path, pipeline: Pipeline) -> None:
    vault = Vault()
    masked = mask_text(pipeline, vault, TEXT).text
    path = tmp_path / "vault.json"
    vault.save(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert Vault.load(path).unmask(masked) == TEXT


def test_label_fixed_by_first_sighting() -> None:
    labels: LruTtlCache[str] = LruTtlCache(100, 60.0)
    secret = b"s" * 32
    first = Vault(secret, labels).placeholder("jdoe", "USERNAME")
    second = Vault(secret, labels).placeholder("jdoe", "PERSON")  # another request, other label
    assert first == second
    assert first.startswith("[USERNAME_")


def test_same_value_one_placeholder_within_vault() -> None:
    vault = Vault()
    assert vault.placeholder("jdoe", "USERNAME") == vault.placeholder("jdoe", "PERSON")


def test_case_and_whitespace_are_preserved_exactly_after_save(tmp_path: Path) -> None:
    values = ['Example "Secret"', 'example "secret"', 'Example  "Secret"', ' Example "Secret" ']
    vault = Vault()
    tokens = [vault.placeholder(value, "SECRET") for value in values]
    assert len(set(tokens)) == len(values)
    path = tmp_path / "vault.json"
    vault.save(path)
    restored = Vault.load(path)
    assert [restored.unmask(token) for token in tokens] == values
    assert [restored.placeholder(value, "SECRET") for value in values] == tokens


def test_old_short_hash_collision_does_not_alias_across_requests() -> None:
    # With this key both values have the old six-character HMAC prefix ea9816.
    secret = b"s" * 32
    first = Vault(secret).placeholder("synthetic-value-2732", "USERNAME")
    second = Vault(secret).placeholder("synthetic-value-4838", "USERNAME")
    assert first != second


def test_existing_six_character_vaults_remain_readable(tmp_path: Path) -> None:
    path = tmp_path / "old-vault.json"
    token = "[EMAIL_abcdef]"
    value = "Example.Name@example.com"
    path.write_text(json.dumps({"secret": (b"s" * 32).hex(), "map": {token: value}}), encoding="utf-8")
    vault = Vault.load(path)
    assert vault.unmask(token) == value
    assert vault.placeholder(value, "EMAIL") == token
