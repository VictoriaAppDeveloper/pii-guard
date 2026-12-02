"""Rebuild repair-v1 with no model calls or downloads."""

from pathlib import Path

from pii_guard.repair_pilot_data import write_repair_pilot_data


def main() -> None:
    """Prepare frozen train supervision and fresh held-out controls."""
    root = Path(__file__).resolve().parents[1]
    write_repair_pilot_data(root / "examples/train/repair-v1", root / "examples")
    print("Prepared synthetic repair-v1: train=240 validation=72 test=72")


if __name__ == "__main__":
    main()
