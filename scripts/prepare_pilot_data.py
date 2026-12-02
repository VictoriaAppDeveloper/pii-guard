"""Rebuild the fully local, authored pilot dataset and validate regression isolation."""

from pathlib import Path

from pii_guard.pilot_data import write_pilot_data


def main() -> None:
    """Write the fixed pilot-v1 artifacts relative to the repository root."""
    root = Path(__file__).resolve().parents[1]
    write_pilot_data(root / "examples/train/pilot-v1", root / "examples/eval")
    print("Prepared synthetic pilot-v1: train=144 validation=72 test=72")


if __name__ == "__main__":
    main()
