"""Install the checksum-pinned Gitleaks binary into the ignored project cache."""

from __future__ import annotations

import hashlib
import io
import os
import platform
import tarfile
import urllib.request
from pathlib import Path

VERSION = "8.30.1"
# Release asset digests published by github.com/gitleaks/gitleaks.
ASSETS = {
    ("Linux", "x86_64"): ("linux_x64", "551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb"),
    ("Linux", "aarch64"): ("linux_arm64", "e4a487ee7ccd7d3a7f7ec08657610aa3606637dab924210b3aee62570fb4b080"),
    ("Darwin", "x86_64"): ("darwin_x64", "dfe101a4db2255fc85120ac7f3d25e4342c3c20cf749f2c20a18081af1952709"),
    ("Darwin", "arm64"): ("darwin_arm64", "b40ab0ae55c505963e365f271a8d3846efbc170aa17f2607f13df610a9aeb6a5"),
}
MAX_ARCHIVE_BYTES = 20 * 1024 * 1024
MAX_BINARY_BYTES = 64 * 1024 * 1024
DESTINATION = Path(__file__).resolve().parents[1] / ".cache" / "tools" / "gitleaks"


def verified_binary(archive: bytes, digest: str) -> bytes:
    """Verify the archive before reading its single expected regular binary member."""
    if hashlib.sha256(archive).hexdigest() != digest:
        raise ValueError("Gitleaks archive checksum mismatch")
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as bundle:
        member = bundle.getmember("gitleaks")
        if not member.isfile() or not 0 < member.size <= MAX_BINARY_BYTES:
            raise ValueError("Invalid Gitleaks binary member")
        stream = bundle.extractfile(member)
        if stream is None:
            raise ValueError("Gitleaks binary is missing")
        with stream:
            binary = stream.read(MAX_BINARY_BYTES + 1)
        if len(binary) != member.size:
            raise ValueError("Invalid Gitleaks binary size")
        return binary


def main() -> int:
    """Download a fixed public asset, verify it, and install only inside this project."""
    asset = ASSETS.get((platform.system(), platform.machine()))
    if asset is None:
        raise ValueError("Unsupported platform; use Linux, macOS or WSL")
    name, digest = asset
    url = f"https://github.com/gitleaks/gitleaks/releases/download/v{VERSION}/gitleaks_{VERSION}_{name}.tar.gz"
    request = urllib.request.Request(url, headers={"User-Agent": "Codex/pii-guard-security-setup"})
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 -- fixed HTTPS release URL
        archive = response.read(MAX_ARCHIVE_BYTES + 1)
    if len(archive) > MAX_ARCHIVE_BYTES:
        raise ValueError("Gitleaks archive exceeds size limit")
    binary = verified_binary(archive, digest)
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    temporary = DESTINATION.with_suffix(".download")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o700)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(binary)
        temporary.replace(DESTINATION)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Installed Gitleaks {VERSION} in .cache/tools/gitleaks (SHA-256 verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
