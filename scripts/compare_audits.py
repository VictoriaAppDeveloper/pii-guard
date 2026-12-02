"""Offline comparison of synthetic audits with the sensitive pass off and on."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pii_guard.audit_compare import compare_audits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pass_off", type=Path)
    parser.add_argument("pass_on", type=Path)
    args = parser.parse_args()
    try:
        result = compare_audits(args.pass_off, args.pass_on)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Cannot compare reports: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
