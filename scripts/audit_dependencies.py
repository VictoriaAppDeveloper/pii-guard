"""Check locked public package names and versions against OSV; never upload source."""

from __future__ import annotations

import json
import sys
import tomllib
import urllib.request
from pathlib import Path
from typing import Any

LOCK = Path(__file__).resolve().parents[1] / "uv.lock"
ENDPOINT = "https://api.osv.dev/v1/querybatch"
MAX_RESPONSE_BYTES = 4 * 1024 * 1024


def locked_packages(path: Path) -> list[tuple[str, str]]:
    """Return every registry version, including alternative platform resolutions."""
    lock = tomllib.loads(path.read_text(encoding="utf-8"))
    return sorted(
        {
            (package["name"], package["version"].split("+", 1)[0])
            for package in lock["package"]
            if "registry" in package.get("source", {})
        }
    )


def query(packages: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """Send only public dependency identifiers and reject incomplete advisory results."""
    payload = {
        "queries": [{"package": {"name": name, "ecosystem": "PyPI"}, "version": version} for name, version in packages]
    }
    request = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "Codex/pii-guard-dependency-audit"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 -- fixed HTTPS advisory endpoint
        content = response.read(MAX_RESPONSE_BYTES + 1)
    if len(content) > MAX_RESPONSE_BYTES:
        raise ValueError("Advisory response exceeds size limit")
    result = json.loads(content)
    rows = result.get("results") if isinstance(result, dict) else None
    if not isinstance(rows, list) or len(rows) != len(packages):
        raise ValueError("Incomplete advisory response")
    for row in rows:
        if not isinstance(row, dict) or row.get("next_page_token") or "error" in row:
            raise ValueError("Incomplete advisory response")
        if not isinstance(row.get("vulns", []), list) or any(
            not isinstance(vuln, dict) or not isinstance(vuln.get("id"), str) for vuln in row.get("vulns", [])
        ):
            raise ValueError("Invalid advisory response")
    return rows


def main() -> int:
    """Fail on known advisories or an unavailable/incomplete vulnerability database."""
    try:
        packages = locked_packages(LOCK)
        if not packages:
            raise ValueError("Lockfile has no registry packages")
        results = query(packages)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Dependency audit incomplete ({type(exc).__name__})", file=sys.stderr)
        return 2
    affected = 0
    for (name, version), result in zip(packages, results, strict=True):
        for vulnerability in result.get("vulns", []):
            affected += 1
            # JSON quoting prevents an advisory ID from injecting terminal control characters.
            print(json.dumps({"package": name, "version": version, "advisory": vulnerability["id"]}))
    print(f"Checked {len(packages)} locked package versions; {affected} advisory matches")
    return int(affected > 0)


if __name__ == "__main__":
    raise SystemExit(main())
