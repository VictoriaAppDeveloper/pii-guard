"""Bounded, offline CPU LoRA pilot on explicit synthetic training records."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pii_guard.benchmark_schema import SENSITIVE_DESCRIPTIONS, checkpoint_limits, schema_definition, schema_metadata
from pii_guard.model_benchmark import ROOT, _model_fingerprints, _peak_rss, configure_offline
from pii_guard.reporting import validate_report_path, write_report

MAX_TRAIN_BYTES = 32 * 1024 * 1024
MAX_TRAIN_RECORDS = 10_000
TRAINING_QUERY_POLICY = "targeted-query-v2"
EXPLICIT_QUERY_POLICY = "explicit-negative-queries-v3"
COMPLETE_QUERY_POLICY = "sensitive-complete-v1"
SUPERVISED_TYPES = (
    "person",
    "email",
    "medical_condition",
    "medical_treatment",
    "personal_financial_situation",
    "indirect_personal_identifier",
)


def training_query_types(row: dict[str, Any]) -> tuple[str, ...]:
    """Query only explicitly supervised categories; absence is not a negative label."""
    group, spans = row.get("group"), row.get("pii")
    if not isinstance(group, str) or not isinstance(spans, list):
        raise ValueError("training group and pii required")
    parts = group.split(":")
    if len(parts) != 2 or parts[1] not in {"positive", "negative"}:
        raise ValueError("training group must be raw_type:positive|negative")
    raw_type, polarity = parts
    if bool(spans) != (polarity == "positive"):
        raise ValueError("training group polarity must match gold spans")
    labels, _ = schema_definition("sensitive-v1")
    explicit = row.get("query_types")
    if "supervision_policy" in row:
        if row["supervision_policy"] != COMPLETE_QUERY_POLICY:
            raise ValueError("unknown supervision_policy")
        if explicit != list(SENSITIVE_DESCRIPTIONS):
            raise ValueError("complete supervision query_types must be the ordered four sensitive types")
        if raw_type not in labels and (polarity != "negative" or not raw_type or len(raw_type) > 128):
            raise ValueError("complete supervision group must name a gold type or bounded negative topic")
        if polarity == "positive" and not any(
            isinstance(span, dict) and span.get("entity_type") == raw_type for span in spans
        ):
            raise ValueError("positive group raw type must appear in gold spans")
        return tuple(SENSITIVE_DESCRIPTIONS)
    if "query_types" in row:
        if (
            not isinstance(explicit, list)
            or not 1 <= len(explicit) <= len(labels)
            or any(not isinstance(name, str) or name not in labels for name in explicit)
            or len(set(explicit)) != len(explicit)
        ):
            raise ValueError("query_types must contain unique frozen schema types")
        # Broader empty supervision requires an explicitly reviewed negative record.
        # Positives retain one query so unannotated overlapping aliases stay unknown.
        if polarity == "positive" and explicit != [raw_type]:
            raise ValueError("positive query_types must contain only its annotated raw type")
        if polarity == "negative":
            # Explicit queries carry the schema; group can name a neutral topic.
            if not raw_type or len(raw_type) > 128:
                raise ValueError("explicit negative group requires a bounded topic")
            return tuple(explicit)
    if raw_type == "public":
        if polarity != "negative":
            raise ValueError("public group must be negative")
        return SUPERVISED_TYPES
    if raw_type not in labels:
        raise ValueError("training group must name a frozen schema raw type")
    if any(not isinstance(span, dict) or span.get("entity_type") != raw_type for span in spans):
        raise ValueError("training group raw type must match every gold span")
    return (raw_type,)


def validate_paths(model_dir: Path, train_file: Path, output_dir: Path, max_steps: int) -> None:
    """Reject remote bases, ambiguous splits, excessive steps and overwrite."""
    if not 1 <= max_steps <= 500:
        raise ValueError("max_steps must be within 1..500")
    if not model_dir.is_dir() or checkpoint_limits(model_dir)["max_width"] != 8:
        raise ValueError("existing local base with max_width=8 required")
    if not train_file.is_file() or train_file.name != "train.jsonl":
        raise ValueError("explicit train.jsonl required; held-out files cannot train")
    if not output_dir.resolve().is_relative_to((ROOT / ".cache").resolve()):
        raise ValueError("output_dir must be under project .cache")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError("output_dir must be new or empty")


def load_records(path: Path) -> list[dict[str, Any]]:
    """Read only the explicit bounded train split; never search other splits."""
    if path.stat().st_size > MAX_TRAIN_BYTES:
        raise ValueError("training file exceeds size bound")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not 1 <= len(rows) <= MAX_TRAIN_RECORDS or any(not isinstance(row, dict) for row in rows):
        raise ValueError("training file requires 1..10000 object records")
    ids = [row.get("id") for row in rows]
    if any(not isinstance(value, str) or not value.strip() for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("training IDs must be nonempty and unique")
    for row in rows:
        training_query_types(row)
    if len({row.get("supervision_policy") == COMPLETE_QUERY_POLICY for row in rows}) != 1:
        raise ValueError("cannot mix complete-policy and legacy training records")
    return rows


def example_payload(row: dict[str, Any], splitter: Callable[..., Iterable[tuple[str, int, int]]]) -> dict[str, Any]:
    """Validate all gold against actual model words and select explicit supervision."""
    labels, descriptions = schema_definition("sensitive-v1")
    text, spans = row.get("text"), row.get("pii")
    if not isinstance(text, str) or not text or len(text) > 100_000 or not isinstance(spans, list):
        raise ValueError("invalid training text or pii")
    if any(not isinstance(row.get(key), str) or not row[key].strip() for key in ("id", "lang", "group")):
        raise ValueError("id, lang and group required")
    keep = row.get("keep")
    if not isinstance(keep, list) or any(not isinstance(item, str) or not item or item not in text for item in keep):
        raise ValueError("invalid keep fragments")
    words = list(splitter(text, lower=False))
    queried = training_query_types(row)
    entities: dict[str, list[dict[str, Any]]] = {name: [] for name in queried}
    complete = row.get("supervision_policy") == COMPLETE_QUERY_POLICY
    boundaries: list[tuple[str, int, int]] = []
    for span in spans:
        if not isinstance(span, dict):
            raise ValueError("gold span must be an object")
        kind, start, end, fragment = (span.get(key) for key in ("entity_type", "start", "end", "text"))
        if (
            not isinstance(kind, str)
            or kind not in labels
            or span.get("label") != labels[kind].value
            or type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(text)
            or text[start:end] != fragment
        ):
            raise ValueError("invalid gold type, label or offsets")
        selected = [(a, b) for _, a, b in words if a < end and b > start]
        if not selected or selected[0][0] != start or selected[-1][1] != end or len(selected) > 8:
            raise ValueError("gold span is not representable within 8 model words")
        if any(start < b and end > a and (not complete or kind == other) for other, a, b in boundaries):
            raise ValueError("overlapping gold spans")
        boundaries.append((kind, start, end))
        if kind in entities:
            entities[kind].append({"text": fragment, "start": start, "end": end})
    return {
        "text": text,
        "entities": entities,
        "entity_descriptions": {name: descriptions[name] for name in queried if name in descriptions},
    }


def training_options(output_dir: Path, samples: int, max_steps: int, seed: int) -> dict[str, Any]:
    """Return the frozen pilot configuration, with no evaluation/checkpoint selection."""
    return dict(
        output_dir=str(output_dir),
        num_epochs=math.ceil(max_steps / samples),
        max_steps=max_steps,
        batch_size=1,
        gradient_accumulation_steps=1,
        encoder_lr=1e-4,
        task_lr=3e-4,
        scheduler_type="constant",
        warmup_ratio=0.05,
        use_lora=True,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        lora_target_modules=["encoder.query", "encoder.value", "span_rep", "count_embed", "count_pred"],
        save_adapter_only=True,
        eval_strategy="no",
        save_best=False,
        early_stopping=False,
        fp16=False,
        bf16=False,
        num_workers=0,
        pin_memory=False,
        seed=seed,
        deterministic=True,
        strict_training=True,
        skip_step_errors=False,
        ignore_nonfinite_losses=False,
        allow_invalid_samples=False,
        report_to_wandb=False,
        logging_steps=10,
        validate_data=True,
    )


def fingerprints(directory: Path) -> dict[str, str]:
    """Fingerprint every final adapter artifact without importing model code."""
    result: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            with path.open("rb") as stream:
                result[str(path.relative_to(directory))] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def run(
    model_dir: Path,
    train_file: Path,
    output_dir: Path,
    max_steps: int = 180,
    max_train_samples: int | None = None,
    seed: int = 20261116,
) -> dict[str, Any]:
    """Train one predetermined final adapter with strict, local data validation."""
    started = time.perf_counter()
    validate_paths(model_dir, train_file, output_dir, max_steps)
    rows = load_records(train_file)
    if max_train_samples is not None and not 1 <= max_train_samples <= len(rows):
        raise ValueError("max_train_samples must be within the available training records")
    configure_offline()
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from gliner2.processor import SamplingConfig, SchemaTransformer
    from gliner2.training.data import InputExample, TrainingDataset
    from gliner2.training.trainer import ExtractorTrainer, TrainingConfig

    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    from pii_guard.detectors.model_loading import load_local_model

    model = load_local_model(str(model_dir.resolve())).to("cpu").float()
    sampling = SamplingConfig(
        remove_entities_prob=0, shuffle_entities=False, remove_entity_prob=0, synthetic_entity_label_prob=0
    )
    processor = SchemaTransformer(
        tokenizer=model.processor.tokenizer,
        token_pooling=model.processor.token_pooling,
        word_splitter=model.processor.word_splitter,
        sampling_config=sampling,
    )
    # Validate the entire train split even when a smoke run uses only its prefix.
    examples = [InputExample(**example_payload(row, processor.word_splitter)) for row in rows]
    validation = TrainingDataset(examples).validate()
    selected = examples if max_train_samples is None else examples[:max_train_samples]
    selected_rows = rows[: len(selected)]
    complete = selected_rows[0].get("supervision_policy") == COMPLETE_QUERY_POLICY
    target_schema = {}
    if complete:
        from pii_guard.detectors.dual_ner import composition_metadata

        target_schema = composition_metadata(True)["stages"]["sensitive"]
    options = training_options(output_dir, len(selected), max_steps, seed)
    trainer = ExtractorTrainer(model, TrainingConfig(**options), processor=processor)
    parameters = list(trainer.model.parameters())
    counts = {
        "trainable": sum(p.numel() for p in parameters if p.requires_grad),
        "total": sum(p.numel() for p in parameters),
    }
    setup_seconds = time.perf_counter() - started
    train_started = time.perf_counter()
    result = trainer.train(train_data=selected)
    train_seconds = time.perf_counter() - train_started
    final = output_dir / "final"
    if not (final / "adapter_config.json").is_file() or not (final / "adapter_model.safetensors").is_file():
        raise RuntimeError("trainer did not save the predetermined native PEFT adapter")
    if result["total_steps"] != max_steps:
        raise RuntimeError("trainer did not complete requested optimizer steps")
    if complete:
        manifest = {
            "format_version": 1,
            "training_policy": COMPLETE_QUERY_POLICY,
            "required_composition": "dual-sensitive-v1",
            "target_schema_sha256": target_schema["schema_sha256"],
            "supervised_types": list(SENSITIVE_DESCRIPTIONS),
        }
        with (final / "pii_guard_adapter.json").open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    history = result["train_metrics_history"]
    losses = [float(item["loss"]) for item in history if "loss" in item]
    return {
        "config": options,
        "sampling_config": asdict(sampling),
        "description_sampling": "Library randomly includes/omits unchanged descriptions; fixed seed; no override",
        "schema": schema_metadata("sensitive-v1"),
        **({"schema_role": "definitions_catalog", "target_schema": target_schema} if complete else {}),
        "training_query_policy": (
            COMPLETE_QUERY_POLICY
            if complete
            else EXPLICIT_QUERY_POLICY
            if any("query_types" in row for row in selected_rows)
            else TRAINING_QUERY_POLICY
        ),
        "training_conditioning": (
            "All four sensitive types per record; identical schema and descriptions to the adapted inference stage"
            if complete
            else "Per-record schema subsets; inference uses the full sensitive-v1 schema"
        ),
        "supervised_types": list(dict.fromkeys(name for row in selected_rows for name in training_query_types(row))),
        "per_record_query_counts": [
            {
                "id": row["id"],
                "query_count": len(training_query_types(row)),
                "selected_for_training": index < len(selected),
            }
            for index, row in enumerate(rows)
        ],
        "packages": {name: importlib.metadata.version(name) for name in ("gliner2", "torch", "peft")},
        "base_dir": str(model_dir.resolve()),
        "base_fingerprints_sha256": _model_fingerprints(model_dir),
        "train_file": str(train_file.resolve()),
        "train_sha256": hashlib.sha256(train_file.read_bytes()).hexdigest(),
        "train_records": len(rows),
        "selected_records": len(selected),
        "validation": validation,
        "held_out_data_used": False,
        "checkpoint_selection": "predetermined final; no evaluation",
        "parameters": counts,
        "optimizer_steps": result["total_steps"],
        "train_metrics_history": history,
        "loss_summary": {
            "logged_samples": len(losses),
            "first": losses[0] if losses else None,
            "last": losses[-1] if losses else None,
            "minimum": min(losses) if losses else None,
            "mean": sum(losses) / len(losses) if losses else None,
        },
        "setup_seconds": setup_seconds,
        "train_seconds": train_seconds,
        "peak_rss": _peak_rss(),
        "adapter_dir": str(final.resolve()),
        "adapter_fingerprints_sha256": fingerprints(final),
    }


def main(argv: list[str] | None = None) -> int:
    """Run the pilot and exclusively create its JSON summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "train-file", "output-dir", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=180)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--seed", type=int, default=20261116)
    parser.add_argument("--include-sensitive", action="store_true", help="write private details under .cache/ only")
    args = parser.parse_args(argv)
    validate_report_path(args.report, args.include_sensitive)
    if args.report.exists():
        raise ValueError("report already exists")
    report = run(args.model_dir, args.train_file, args.output_dir, args.max_steps, args.max_train_samples, args.seed)
    write_report(report, args.report, include_sensitive=args.include_sensitive, exclusive=True)
    return 0
