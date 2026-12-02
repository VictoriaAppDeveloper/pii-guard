"""Command line: scan / mask / unmask files or stdin, and run the proxy."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

from pii_guard import logs
from pii_guard.config import ConfigError, Settings
from pii_guard.detectors.base import DetectorError
from pii_guard.documents.extract import Document, UnsupportedFileError, load
from pii_guard.engine.pipeline import Pipeline
from pii_guard.launcher import LaunchError, launch
from pii_guard.service import REVIEWED, Reviewer, mask_all, mask_document
from pii_guard.types import Finding
from pii_guard.vault import Vault

# Outside any repository, so a vault full of PII is never committed by accident.
DEFAULT_VAULT = Path(os.environ.get("XDG_STATE_HOME", "~/.local/state")).expanduser() / "pii-guard" / "vault.json"
VAULT_DIR_MODE = 0o700
PREVIEW_CHARS = 2
EXIT_DETECTOR = 3


def _read(source: str) -> Document:
    if source == "-":
        return Document(text=sys.stdin.read())
    return load(Path(source))


def _write(target: str | None, text: str) -> None:
    if target is None or target == "-":
        sys.stdout.write(text)
    else:
        Path(target).write_text(text, encoding="utf-8")


def _preview(value: str, show: bool) -> str:
    if show:
        return value
    return value[:PREVIEW_CHARS] + "…" if len(value) > PREVIEW_CHARS else "…"


def _keep_all(review: list[Finding], text: str) -> set[int]:
    return set()


def _reviewer(mode: str) -> Reviewer:
    if mode == "ask":
        from pii_guard.review import interactive

        return interactive
    return _keep_all if mode == "keep" else mask_all


def cmd_scan(args: argparse.Namespace, pipeline: Pipeline) -> int:
    result = mask_document(pipeline, Vault(), _read(args.source), mask_all)
    for f in result.findings:
        decision = "review" if REVIEWED in f.sources else "mask"
        sources = ",".join(sorted(f.sources - {REVIEWED}))
        print(
            f"{f.start:>7}-{f.end:<7} {f.label:<10} {f.score:.2f} {decision:<6} {sources:<20} "
            f"{_preview(f.text, args.show_values)!r}"
        )
    _report_degraded(result.degraded)
    return 0


def cmd_mask(args: argparse.Namespace, pipeline: Pipeline) -> int:
    vault_path = Path(args.vault)
    vault = Vault.load(vault_path) if vault_path.exists() else Vault()
    result = mask_document(pipeline, vault, _read(args.source), _reviewer(args.review))
    _write(args.output, result.text)
    vault_path.parent.mkdir(mode=VAULT_DIR_MODE, parents=True, exist_ok=True)
    vault.save(vault_path)
    masked = sum(1 for f in result.findings if f.decision == "mask")
    print(f"pii-guard: masked {masked} fragment(s); vault: {vault_path} (contains PII, keep it local)", file=sys.stderr)
    _report_degraded(result.degraded)
    return 0


def cmd_eval(args: argparse.Namespace, pipeline: Pipeline) -> int:
    from pii_guard.evaluation import evaluate, load_cases, render

    report = evaluate(pipeline, load_cases(Path(args.cases)))
    sys.stdout.write(render(report))
    return 0


def cmd_unmask(args: argparse.Namespace) -> int:
    vault = Vault.load(Path(args.vault))
    text = sys.stdin.read() if args.source == "-" else Path(args.source).read_text(encoding="utf-8")
    _write(args.output, vault.unmask(text))
    return 0


def cmd_serve(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    from pii_guard.proxy.app import create_app

    uvicorn.run(create_app(settings), host=args.host, port=args.port, fd=args.fd, log_config=None)
    return 0


def _report_degraded(degraded: list[str]) -> None:
    if degraded:
        print(f"pii-guard: WARNING detectors skipped: {', '.join(degraded)}", file=sys.stderr)


def _guard_remote(command: str, settings: Settings) -> None:
    """A remote LLM would receive the unmasked text: the opposite of what this tool is for."""
    if not settings.llm_enabled or not settings.llm_is_remote:
        return
    if command == "eval":
        print(
            "pii-guard: WARNING the LLM is remote (cloud model or non-local URL); "
            "the case file is sent there unmasked. Use fabricated data only.",
            file=sys.stderr,
        )
        return
    if not settings.allow_remote_llm:
        raise ConfigError(
            f"model {settings.ollama_model!r} at {settings.ollama_url} is remote: the unmasked text would "
            "leave this machine. Use a local model, or set PII_GUARD_ALLOW_REMOTE_LLM=1 if you really mean it."
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pii-guard", description="Mask personal data before it leaves your machine.")
    parser.add_argument("--debug", action="store_true", help="verbose logs to stderr")
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="list findings without changing anything")
    scan.add_argument("source", help="file path or - for stdin")
    scan.add_argument("--show-values", action="store_true", help="print full values (they are PII)")

    mask = sub.add_parser("mask", help="replace PII with placeholders")
    mask.add_argument("source", help="file path or - for stdin")
    mask.add_argument("-o", "--output", help="output file (default stdout)")
    mask.add_argument("--vault", default=str(DEFAULT_VAULT), help="placeholder map, created or extended")
    mask.add_argument(
        "--review",
        choices=("ask", "mask", "keep"),
        default="mask",
        help="doubtful cases: ask interactively, mask all (default) or keep all",
    )

    unmask = sub.add_parser("unmask", help="restore values in an LLM answer")
    unmask.add_argument("source", help="file path or - for stdin")
    unmask.add_argument("-o", "--output")
    unmask.add_argument("--vault", default=str(DEFAULT_VAULT))

    evaluate = sub.add_parser("eval", help="measure leaks and over-masking on labelled cases")
    evaluate.add_argument("cases", nargs="?", default="examples/eval/cases.jsonl", help="JSON Lines case file")

    serve = sub.add_parser("serve", help="run the masking proxy for Anthropic/OpenAI APIs")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8787)
    serve.add_argument("--fd", type=int, help=argparse.SUPPRESS)
    for name in ("claude", "codex"):
        agent = sub.add_parser(name, help=f"start {name} with a managed local PII proxy")
        agent.add_argument("agent_args", nargs=argparse.REMAINDER, help="agent options after --")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logs.setup(args.debug)
    try:
        settings = Settings.from_env()
        if args.command in {"claude", "codex"}:
            return launch(args.command, args.agent_args, settings)
        _guard_remote(args.command, settings)
        if args.command == "unmask":
            return cmd_unmask(args)
        if args.command == "serve":
            return cmd_serve(args, settings)
        if getattr(args, "review", None) == "ask":
            settings = replace(settings, llm_reasons=True)  # a human will read the reasons
        pipeline = Pipeline(settings)
        if args.command == "eval":
            return cmd_eval(args, pipeline)
        return cmd_scan(args, pipeline) if args.command == "scan" else cmd_mask(args, pipeline)
    except (ConfigError, UnsupportedFileError, FileNotFoundError, ValueError) as exc:
        print(f"pii-guard: error: {exc}", file=sys.stderr)
        return 2
    except DetectorError as exc:
        # Nothing was written: masking without a required detector would be unsafe.
        print(f"pii-guard: detector failed, nothing was masked: {exc}", file=sys.stderr)
        return EXIT_DETECTOR
    except LaunchError as exc:
        print(f"pii-guard: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
