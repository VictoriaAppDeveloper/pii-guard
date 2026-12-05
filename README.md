<div align="center">

<img src="docs/assets/logo.svg" alt="PII Guard logo" width="112">

# PII Guard

**Mask personal data locally — before your text reaches a cloud LLM.**

<p>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/platform-Linux-555?style=flat-square" alt="Linux">
  <img src="https://img.shields.io/badge/tests-872%20passing-2EA44F?style=flat-square" alt="872 tests passing">
  <img src="https://img.shields.io/badge/mypy-strict-1F5082?style=flat-square" alt="mypy strict">
  <img src="https://img.shields.io/badge/runs-100%25%20local-6366F1?style=flat-square" alt="Runs 100% local">
</p>

<a href="#-quick-start">Quick start</a> ·
<a href="#-install-globally">Global install</a> ·
<a href="#-swap-the-models">Swap the models</a> ·
<a href="#-languages">Languages</a> ·
<a href="docs/README.pl.md">🇵🇱 Polski</a> ·
<a href="docs/README.ru.md">Русский</a>

</div>

---

## ✨ What it does

PII Guard sits between you and the model. Names, emails, phone numbers, IDs, card numbers
and API keys are replaced with placeholders like `[PERSON_3f9a1c7d90b4e268]` **on your machine**.
The cloud model only sees placeholders; the answer comes back with the real values restored —
including streamed replies.

```
your text ─► regex + checksums ─┐
           ─► NER (GLiNER2)  ───┼─► merge ─► mask ─► cloud LLM ─► unmask ─► you
           ─► local LLM (Ollama)┘
```

- 🤖 **Works with coding agents** — one command starts Claude Code or Codex CLI behind the filter
- 🔌 **HTTP proxy** for the Anthropic Messages API and OpenAI Chat Completions / Responses API
- 📄 **CLI for files** — text, code, logs, PDF, DOCX, CSV/TSV, XLSX
- 🔒 **Fail-closed** — uncertain findings are masked; if the local LLM is down, the request is not sent
- 🧪 **Measured, not promised** — 261-scenario audit suite: **82%** recall deterministic, **96%** with the local LLM pass

> PII Guard reduces risk; it is not a guarantee. Indirect identifiers ("the only surgeon in town N")
> remain the weakest category — check such text yourself.

## 🚀 Quick start

**Requirements:** Python 3.11+, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com).

```bash
git clone https://github.com/VictoriaAppDeveloper/pii-guard.git
cd pii-guard
ollama pull gemma4:e2b       # default local model

./pii claude                 # Claude Code behind the filter
./pii codex                  # or Codex CLI
```

One command checks the local model, starts the filter on a free port and opens the agent;
when you exit, the filter stops. Your normal agent login works — no extra API key needed.
Agent flags go after `--`: `./pii claude -- --model sonnet`.

**CLI and proxy:**

```bash
./pii scan report.pdf                    # show what would be masked
./pii mask clients.xlsx -o masked.csv    # mask a file
cat answer.txt | ./pii unmask -          # restore values in a model's answer
PII_GUARD_LLM=1 ./pii serve              # proxy on http://127.0.0.1:8787
```

Optional neural NER layer (~1 GB, CPU): `uv sync --extra ner`, then explicitly download
the pinned snapshot with `uv run python scripts/download_benchmark_models.py --model pii`
and enable `PII_GUARD_NER=1`. Inference loads local native models only; arbitrary Hub IDs
and custom model code are refused.

## 🌍 Install globally

Use `pii` from any folder — the agent works in your current directory:

```bash
cd pii-guard && uv sync
ln -s "$PWD/.venv/bin/pii-guard" ~/.local/bin/pii    # ~/.local/bin must be in PATH

pii claude
pii scan ~/Documents/contract.pdf
```

The link points to this checkout: if you move the folder, create the link again.

## 💻 Supported OS

| OS | Status |
|---|---|
| 🐧 Linux | ✅ Supported and tested |
| 🍎 macOS | 🟡 Designed for it, not tested yet |
| 🪟 Windows | ⚠️ Not tested — WSL recommended |

## 🔄 Swap the models

Every detection layer is pluggable — change a model with one environment variable,
no code changes:

| Layer | Variable | Default |
|---|---|---|
| Local LLM | `PII_GUARD_OLLAMA_MODEL` | `gemma4:e2b` — any model from Ollama |
| NER | `PII_GUARD_NER_MODEL` | `fastino/gliner2-privacy-filter-PII-multi` |
| Ollama address | `PII_GUARD_OLLAMA_URL` | `http://127.0.0.1:11434` |

```bash
# Heavier model for documents: slower, but catches indirect identifiers
PII_GUARD_LLM=1 PII_GUARD_OLLAMA_MODEL=gemma4:12b-it-qat ./pii mask contract.pdf
```

Tested on an RTX 2070 Mobile (8 GB):

| Model | Core PII recall | Time per case | Best for |
|---|---|---|---|
| `gemma4:e2b` | 96% | 0.8 s | live chat, agents |
| `gemma4:12b-it-qat` | 97% | 5.5 s | documents |

🛡️ **Safety net:** cloud models and non-local Ollama addresses are refused by default,
so a typo in a model name can't send unmasked text to the cloud.
Run `./pii eval` before and after switching models to compare.
All settings are listed in [`.env.example`](.env.example).

## 🗣️ Languages

| Layer | Languages |
|---|---|
| Regex + checksums (emails, phones, cards, IBAN, IDs, keys) | any |
| NER | officially en, fr, es, de, it, pt, nl |
| Local LLM | whatever the model knows |

**Tested on:** 🇬🇧 English · 🇵🇱 Polish · Russian (model benchmark), plus 🇺🇦 Ukrainian,
🇩🇪 German, 🇫🇷 French, 🇪🇸 Spanish, 🇮🇹 Italian and transliteration in the labelled eval set.
All test data is synthetic.

## 📚 More

- [Reference](docs/reference.md) — how the layers work, proxy details, choosing a model, limitations, allow/deny lists
- Research notes and the agent guide are in Russian: [connecting Claude Code and Codex](docs/agents.md),
  [local model benchmark](docs/local-model-benchmark.md), [261-scenario audit](docs/audit-2026-11-14.md)
  and [follow-up results](docs/audit-2026-11-14-followup.md)

## 🛠️ Development

```bash
uv sync
uv run python scripts/install_gitleaks.py  # downloads a checksum-pinned scanner into .cache/
uv run pre-commit install
uv run ruff check && uv run mypy && uv run pytest
```

See [Security](SECURITY.md) for publication precautions and vulnerability reporting.
