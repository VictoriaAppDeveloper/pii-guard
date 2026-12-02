"""Reversible pseudonymization: values ⇄ placeholders like `[PERSON_3f9a1c]`.

Placeholders are an HMAC of the value, so the same value gets the same placeholder in
every request that shares the secret. Conversation history therefore stays consistent
and the prompt cache keeps working, while the value cannot be recovered without the
vault.

The label is fixed by the first sighting of a value: detectors (especially a small LLM)
may call the same value USERNAME once and PERSON the next time, which would otherwise
produce two different placeholders for one entity.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
from pathlib import Path

from pii_guard.engine.cache import LruTtlCache
from pii_guard.types import Decision, Finding

HASH_CHARS = 16
SECRET_BYTES = 32
# Models sometimes retype a token with other case or stray spaces: `[person_3F9A1C…]`, `[ PERSON_3f9a1c… ]`.
LOOSE_PLACEHOLDER_RE = re.compile(r"\[ ?([A-Za-z_]+)_([0-9A-Fa-f]{6,64}) ?\]")
MAX_PLACEHOLDER_LENGTH = 80
VAULT_FILE_MODE = 0o600


class Vault:
    """Maps placeholders back to original values. Holds PII: keep it local."""

    def __init__(self, secret: bytes | None = None, labels: LruTtlCache[str] | None = None) -> None:
        """`labels` is shared across vaults (e.g. proxy requests) to keep labels stable.

        It is keyed by the value's HMAC, so it never holds the values themselves.
        """
        self.secret = secret or secrets.token_bytes(SECRET_BYTES)
        self._labels = labels
        self._by_placeholder: dict[str, str] = {}
        self._by_key: dict[str, str] = {}

    def placeholder(self, value: str, label: str) -> str:
        # Case and whitespace are significant in secrets, paths and tool arguments.
        # Normalizing here would restore distinct originals to the first seen value.
        key = value
        existing = self._by_key.get(key)
        if existing is not None:
            return existing
        digest = hmac.new(self.secret, key.encode(), hashlib.sha256).hexdigest()
        if self._labels is not None:
            remembered = self._labels.get(digest)
            if remembered is None:
                self._labels.put(digest, label)
            else:
                label = remembered
        size = HASH_CHARS
        while (token := f"[{label}_{digest[:size]}]") in self._by_placeholder:
            size += 2  # astronomically rare collision: lengthen instead of overwriting
        self._by_placeholder[token] = value
        self._by_key[key] = token
        return token

    def mask(self, text: str, findings: list[Finding], include_review: bool = True) -> str:
        """Replace findings with placeholders. Review findings are masked unless excluded."""
        allowed = {Decision.MASK, Decision.REVIEW} if include_review else {Decision.MASK}
        parts: list[str] = []
        cursor = 0
        for f in sorted(findings, key=lambda f: f.start):
            if f.decision not in allowed or f.start < cursor:
                continue
            parts.append(text[cursor : f.start])
            parts.append(self.placeholder(text[f.start : f.end], f.label.value))
            cursor = f.end
        parts.append(text[cursor:])
        return "".join(parts)

    def unmask(self, text: str, json_escape: bool = False) -> str:
        """Restore values. With `json_escape` the value is safe inside a JSON string literal."""

        def restore(match: re.Match[str]) -> str:
            value = self._by_placeholder.get(f"[{match.group(1).upper()}_{match.group(2).lower()}]")
            if value is None:
                return match.group(0)
            return json.dumps(value)[1:-1] if json_escape else value

        return LOOSE_PLACEHOLDER_RE.sub(restore, text)

    def __len__(self) -> int:
        return len(self._by_placeholder)

    def save(self, path: Path) -> None:
        """Write the vault readable only by the owner (it contains the original PII)."""
        data = {"secret": self.secret.hex(), "map": self._by_placeholder}
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, VAULT_FILE_MODE)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=1)
        os.chmod(path, VAULT_FILE_MODE)

    @classmethod
    def load(cls, path: Path) -> Vault:
        data = json.loads(path.read_text(encoding="utf-8"))
        vault = cls(bytes.fromhex(data["secret"]))
        for token, value in data["map"].items():
            vault._by_placeholder[token] = value
            vault._by_key[value] = token
        return vault


class StreamUnmasker:
    """Unmasks a token stream where a placeholder may be split across chunks."""

    def __init__(self, vault: Vault, json_escape: bool = False) -> None:
        self._vault = vault
        self._json = json_escape
        self._buffer = ""

    def feed(self, chunk: str) -> str:
        self._buffer += chunk
        cut = self._buffer.rfind("[")
        # Hold back a possible unfinished placeholder at the tail.
        if cut != -1 and "]" not in self._buffer[cut:] and len(self._buffer) - cut < MAX_PLACEHOLDER_LENGTH:
            ready, self._buffer = self._buffer[:cut], self._buffer[cut:]
        else:
            ready, self._buffer = self._buffer, ""
        return self._vault.unmask(ready, self._json)

    def flush(self) -> str:
        ready, self._buffer = self._buffer, ""
        return self._vault.unmask(ready, self._json)
