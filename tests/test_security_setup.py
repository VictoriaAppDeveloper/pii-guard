"""Scanner archives must be pinned and cannot extract links or arbitrary paths."""

from __future__ import annotations

import hashlib
import io
import runpy
import tarfile
from pathlib import Path
from typing import Any

import pytest


def archive(*, link: bool = False) -> bytes:
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as bundle:
        member = tarfile.TarInfo("gitleaks")
        payload = b"synthetic executable bytes"
        if link:
            member.type = tarfile.SYMTYPE
            member.linkname = "../../outside"
        else:
            member.size = len(payload)
        bundle.addfile(member, None if link else io.BytesIO(payload))
        unexpected = tarfile.TarInfo("../../unexpected")
        unexpected.size = 4
        bundle.addfile(unexpected, io.BytesIO(b"fake"))
    return output.getvalue()


@pytest.fixture
def installer() -> dict[str, Any]:
    script = Path(__file__).resolve().parents[1] / "scripts/install_gitleaks.py"
    return runpy.run_path(str(script))


def test_scanner_checksum_is_verified_before_archive_parsing(installer: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="checksum mismatch"):
        installer["verified_binary"](b"not an archive", "0" * 64)


def test_only_regular_expected_binary_is_read(installer: dict[str, Any]) -> None:
    data = archive()
    assert installer["verified_binary"](data, hashlib.sha256(data).hexdigest()) == b"synthetic executable bytes"
    linked = archive(link=True)
    with pytest.raises(ValueError, match="binary member"):
        installer["verified_binary"](linked, hashlib.sha256(linked).hexdigest())


@pytest.fixture
def dependency_audit() -> dict[str, Any]:
    script = Path(__file__).resolve().parents[1] / "scripts/audit_dependencies.py"
    return runpy.run_path(str(script))


def test_dependency_query_sends_only_package_identifiers(
    dependency_audit: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    def respond(request: Any, **kwargs: object) -> io.BytesIO:
        assert json.loads(request.data) == {
            "queries": [{"package": {"name": "torch", "ecosystem": "PyPI"}, "version": "2.15.0"}]
        }
        assert "Codex" in request.get_header("User-agent")
        assert kwargs["timeout"] == 30
        return io.BytesIO(b'{"results": [{}]}')

    monkeypatch.setattr("urllib.request.urlopen", respond)
    assert dependency_audit["query"]([("torch", "2.15.0")]) == [{}]


@pytest.mark.parametrize("response", [b"{}", b'{"results": []}', b'{"results": [{"next_page_token": "next"}]}'])
def test_incomplete_advisory_response_fails_closed(
    dependency_audit: dict[str, Any], monkeypatch: pytest.MonkeyPatch, response: bytes
) -> None:
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: io.BytesIO(response))
    with pytest.raises(ValueError, match="Incomplete advisory"):
        dependency_audit["query"]([("synthetic-package", "1.0")])
