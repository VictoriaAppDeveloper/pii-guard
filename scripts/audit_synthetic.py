"""Audit the committed synthetic challenge corpus, optionally with local Ollama.

Ignores environment overrides and never calls cloud providers. Exit 1 means leaks,
over-masking, blocked detector errors or round-trip failures were observed. Reports
contain synthetic values and must not be used as a template for logging real PII.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx

from pii_guard.config import DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL, Settings
from pii_guard.detectors.llm import LlmDetector
from pii_guard.engine.pipeline import Pipeline
from pii_guard.evaluation import Case, evaluate, load_cases
from pii_guard.reporting import validate_report_path, write_report
from pii_guard.service import mask_text
from pii_guard.types import Decision
from pii_guard.vault import Vault

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "examples" / "eval" / "adversarial.jsonl"


def local_model_metadata(model: str) -> dict[str, Any]:
    """Reject Ollama remote aliases as well as cloud model names."""
    with httpx.Client(base_url=DEFAULT_OLLAMA_URL, timeout=10, trust_env=False) as client:
        response = client.post("/api/show", json={"model": model})
        response.raise_for_status()
        metadata: dict[str, Any] = response.json()
        if metadata.get("remote_host") or metadata.get("remote_model"):
            raise ValueError("Synthetic audit requires a locally executed model")
        response = client.get("/api/tags")
        response.raise_for_status()
        return next(m for m in response.json()["models"] if m["name"] == model)


def inspect_case(pipeline: Pipeline, case: Case) -> dict[str, Any]:
    report = evaluate(pipeline, [case])
    vault = Vault()
    result = mask_text(pipeline, vault, case.text)
    findings = [f for f in result.findings if f.decision is Decision.MASK]
    return {
        "id": case.id,
        "expected": len(case.pii),
        "masked": sum(report.found.values()),
        "keep_total": len(case.keep),
        "leaks": [{"label": label, "text": text} for _, label, text in report.leaks],
        "overmasked": [text for _, text in report.overmasked],
        "unlocated": [text for _, text in report.unlocated],
        "roundtrip_ok": vault.unmask(result.text) == case.text,
        "seconds": round(report.seconds, 4),
        "output": result.text,
        "findings": [
            {"text": f.text, "label": f.label.value, "score": f.score, "sources": sorted(f.sources)} for f in findings
        ],
    }


def run(
    llm: bool, corpus: Path = CORPUS, model_name: str = DEFAULT_OLLAMA_MODEL, sensitive: bool = True
) -> dict[str, Any]:
    settings = Settings(llm_enabled=llm, ollama_model=model_name, ollama_keep_alive="30m", llm_sensitive=sensitive)
    if settings.llm_is_remote:
        raise ValueError("Synthetic audit requires a locally executed model")
    model = local_model_metadata(model_name) if llm else None
    raw = [json.loads(line) for line in corpus.read_text().splitlines() if line.strip()]
    cases = load_cases(corpus)
    pipeline = Pipeline(settings)
    results: list[dict[str, Any]] = []
    try:
        for number, (case, meta) in enumerate(zip(cases, raw, strict=True), 1):
            try:
                result = inspect_case(pipeline, case)
            except Exception as exc:  # Keep blocked cases separate from successful masking.
                result = {
                    "id": case.id,
                    "expected": len(case.pii),
                    "keep_total": len(case.keep),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            result["group"] = meta.get("group", meta.get("lang", "other"))
            results.append(result)
            if number % 10 == 0 or number == len(cases):
                print(f"{'regex+llm' if llm else 'regex'}: {number}/{len(cases)}", flush=True)
    finally:
        for detector in pipeline.detectors:
            if isinstance(detector, LlmDetector):
                detector.close()
    groups: dict[str, Counter[str]] = {}
    totals: Counter[str] = Counter()
    for result in results:
        counts = Counter(
            cases=1,
            expected=result["expected"],
            masked=result.get("masked", 0),
            leaks=len(result.get("leaks", [])),
            keep_total=result["keep_total"],
            overmasked=len(result.get("overmasked", [])),
            errors=int("error" in result),
            roundtrip_failures=int(result.get("roundtrip_ok") is False),
        )
        groups.setdefault(result["group"], Counter()).update(counts)
        totals.update(counts)
    return {
        "mode": "regex+llm" if llm else "regex",
        "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "settings": asdict(settings),
        "model": model,
        "totals": dict(totals),
        "groups": {key: dict(value) for key, value in groups.items()},
        "cases": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", action="store_true", help="include local gemma4:e2b")
    parser.add_argument("--cases", type=Path, default=CORPUS, help="labelled JSONL cases; use fabricated values only")
    parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL, help="installed local Ollama model")
    parser.add_argument("--no-sensitive", action="store_true", help="measure the original identity-only LLM pass")
    parser.add_argument("--output", type=Path, required=True, help="JSON report, containing only synthetic data")
    parser.add_argument("--include-sensitive", action="store_true", help="write private details under .cache/ only")
    args = parser.parse_args()
    validate_report_path(args.output, args.include_sensitive)
    report = run(args.llm, args.cases, args.model, not args.no_sensitive)
    write_report(report, args.output, include_sensitive=args.include_sensitive)
    print(json.dumps(report["totals"], ensure_ascii=False))
    return int(any(report["totals"][key] for key in ("leaks", "overmasked", "errors", "roundtrip_failures")))


if __name__ == "__main__":
    raise SystemExit(main())
