"""Offline comparison of synthetic audits with the sensitive pass off and on."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pii_guard.audit_compare import compare_audits
from pii_guard.reporting import public_summary, validate_report_path, write_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pass_off", type=Path)
    parser.add_argument("pass_on", type=Path)
    parser.add_argument("--output", type=Path, help="write JSON instead of printing aggregate metrics")
    parser.add_argument("--include-sensitive", action="store_true", help="write private details under .cache/ only")
    args = parser.parse_args()
    try:
        if args.include_sensitive and args.output is None:
            raise ValueError("Detailed output requires --output under .cache/ or private-reports/")
        if args.output is not None:
            validate_report_path(args.output, args.include_sensitive)
        result = compare_audits(args.pass_off, args.pass_on)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Cannot compare reports ({type(exc).__name__}); check the detailed local inputs.\n")
    if args.output is None:
        print(json.dumps(public_summary(result), ensure_ascii=False, indent=2))
    else:
        write_report(result, args.output, include_sensitive=args.include_sensitive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
