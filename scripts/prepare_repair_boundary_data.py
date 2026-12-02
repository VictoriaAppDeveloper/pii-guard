"""Append bounded role supervision without running a model or changing held-out data."""

from pathlib import Path

from pii_guard.repair_boundary_data import write_repair_boundary_data


def main() -> None:
    """Build the separate 312-row boundary training corpus."""
    root = Path(__file__).resolve().parents[1]
    write_repair_boundary_data(root / "examples/train/repair-v1/boundary", root / "examples")
    print("Prepared repair-v1/boundary: train=312, unchanged original held-out splits")


if __name__ == "__main__":
    main()
