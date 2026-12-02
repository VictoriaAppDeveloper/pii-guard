"""Rebuild the local authored context corpus; never load a model."""

from pathlib import Path

from pii_guard.context_pilot_data import write_context_pilot_data


def main() -> None:
    """Write context-v2 only after checking all existing eval/train JSONL artifacts."""
    root = Path(__file__).resolve().parents[1]
    write_context_pilot_data(root / "examples/train/context-v2", root / "examples")
    print("Prepared synthetic context-v2: train=288 validation=72 test=72")


if __name__ == "__main__":
    main()
