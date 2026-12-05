# PII Guard — reference

[Русская версия](reference.ru.md) · [← README](../README.md)

Details for those who already run PII Guard: how the layers work, what the proxy does,
how to pick a model, limitations and settings. Short overview — in the [README](../README.md).

## Agent launcher: details

One command checks the local model, starts the filter on a free port and opens the agent.
When you exit, the filter stops. No separate proxy terminal and no agent config edits are
needed. The agent's working folder is the one you called the command from.

You need the agent CLI installed, Ollama with `gemma4:e2b` and your normal agent login.
If `claude` or `codex` already works on a subscription, no separate API key is required.
Keys in the environment are supported as an alternative:
`ANTHROPIC_API_KEY` / `ANTHROPIC_AUTH_TOKEN` for Claude, `OPENAI_API_KEY` for Codex.
If Ollama is not running at the default local address, the command starts it.
Models are never downloaded automatically: if one is missing, the `ollama pull` command is shown.
On the first run without `.venv` the wrapper uses `uv` to install dependencies.
The launcher is designed for Linux/macOS.

During startup you see the stages: preparing Ollama, loading and warming up the model,
starting the filter. In a terminal the status updates on one line with elapsed time;
when stderr is redirected, plain lines are printed every 5 seconds. The first run can take
longer: the model is loaded into memory and runs a test request. By default the launcher
asks Ollama to keep the model in memory for 30 minutes (`PII_GUARD_OLLAMA_KEEP_ALIVE`
changes this).

The first message inside the agent can also take a while: the whole context is checked,
including instructions and tool descriptions. Repeated text fields are then served from a
bounded TTL cache. If a check takes longer than 5 seconds, a status with the elapsed time
and the number of checked fields (including cached ones) is shown, followed by a line when
it switches to waiting for the model's answer. Statuses go to stderr and contain only
counters, never request text.

Agent flags go after `--`, e.g. `./pii claude -- --model sonnet`.
From another folder call `/path/to/pii-guard/pii claude`, or set up the global
`pii` command (see the README). Manual mode and protection boundaries —
in the [agent guide](agents.md) (in Russian).

> This is a risk-reducing filter, not a guarantee. Detectors miss some cases (typos,
> indirect identifiers, unusual formats). Under the GDPR, pseudonymised data remains personal
> data (Recital 26), because the vault can restore it.

## How it works

```
text ─► regex+checksums ─┐
     ─► GLiNER2 NER  ────┼─► merge ─► score ≥ 0.70 → mask
     ─► LLM (Ollama) ────┘            score ≥ 0.35 → manual review
                                      otherwise    → keep
```

| Layer | What it catches | Languages | Cost |
|---|---|---|---|
| `regex` (always) | email, phones (`phonenumbers`), cards (Luhn), IBAN (mod-97), Russian INN/SNILS (checksums), IP, API keys/JWT/passwords, private keys, user name in `/home/<user>` paths | any | instant |
| `ner` (optional) | names, addresses, document numbers, logins | officially en/fr/es/de/it/pt/nl | ~1 GB, CPU |
| `llm` (optional) | names in any grammatical case, indirect identifiers ("the only surgeon in clinic N"), borderline cases → `uncertain` | any the model knows | seconds per chunk |

- **Placeholders** `[PERSON_3f9a1c7d90b4e268]` are an HMAC of the exact value (16 hex characters).
  The same value always gets the same token; case and whitespace are preserved, which matters for secrets and tool arguments.
  The label is fixed by the first occurrence: if the LLM calls `jdoe` a USERNAME and later a PERSON, the token does not change.
  Old vaults with short tokens are still readable.
- **Tag mode (`PII_GUARD_LLM_REDACT=1`, off by default).** Confident regex and NER findings are shown to the LLM as tags like `[EMAIL]`, `[PHONE]`, and its findings are mapped back to positions in the original text. Measured on gemma4:e2b: one prompt variant was 3× faster but consistently lost birth dates and addresses; another lost names; the chosen one lost nothing but is only ~20% faster. For a privacy filter recall matters more, so by default the LLM sees the full text.
- **LLM layer speed.** Chunks of one text go to Ollama in parallel (`PII_GUARD_LLM_PARALLEL`). The model generates the `reason` field only with `--review ask`; otherwise it costs extra tokens for nothing.
- **Repeats.** A found value is masked everywhere in the text, even where the detector missed it.
- **LLM hallucination guard.** Every span from the model's answer is looked up in the original text; spans not found are dropped.
- **Tables.** A column header ("Surname", "Email", "Telefon", …) masks the whole column.
- **Fail-closed.** Borderline cases are masked by default. If the LLM layer is enabled but unavailable, the request is not sent.

## CLI

```bash
uv run pii-guard scan report.pdf                    # what was found (values truncated)
uv run pii-guard mask clients.xlsx -o masked.csv    # mask; vault in ~/.local/state/pii-guard/
uv run pii-guard mask notes.txt --review ask        # ask about borderline cases in the terminal
cat answer.txt | uv run pii-guard unmask -          # restore values in an LLM answer
```

Formats: text/code/logs, PDF, DOCX, CSV/TSV, XLSX (type checked by file signature, 50 MB limit).
`--review`: `mask` (default, fail-closed), `ask` (interactive), `keep`.

## Proxy

```bash
PII_GUARD_LLM=1 uv run pii-guard serve              # http://127.0.0.1:8787
```

| Client | Base URL |
|---|---|
| Anthropic SDK / Claude Code (`ANTHROPIC_BASE_URL`) | `http://127.0.0.1:8787/anthropic` |
| OpenAI SDK / Codex CLI (provider `wire_api = "responses"`) | `http://127.0.0.1:8787/openai/v1` |

- Masked: system/instructions, messages, `tool_use`/`tool_result`, tool call arguments and results,
  tool descriptions, metadata and text documents (including titles and context).
- Claude thinking blocks are not modified: if PII is found in open signed thinking, the request is blocked.
  Opaque encrypted provider state is passed through as is; start new conversations through the proxy.
- Base64 images and PDFs cannot be checked, so by default such a request gets 422 (`PII_GUARD_PROXY_ALLOW_BINARY=1` lets them through).
- `PII_GUARD_PROXY_BLOCK_ON_REVIEW=1`: on borderline cases the proxy answers 422 with a list of labels instead of sending — manual moderation. Then you decide: add the term to the allowlist or denylist, or mask the text with `pii-guard mask --review ask`.
- `PII_GUARD_PROXY_HINT=1`: if something was masked, the proxy appends a short hint to the system prompt (`instructions` for Responses): `[LABEL_hex]` tokens are real values, don't comment on them and copy them verbatim. The model then less often answers "the data is hidden" or refuses. Off by default because it changes your request. Unmasking tolerates case and whitespace inside the brackets, but a token with an ellipsis (`[PERSON_…]`) cannot be restored.
- Supported: `/v1/messages`, `/v1/messages/count_tokens`, `/v1/chat/completions`, `/v1/responses`
  and `/v1/responses/compact`; other paths get 404 (fail-closed). Unknown content types get 422.
- Responses: send the full history in `input`; remote history (`previous_response_id`, `conversation`),
  stored prompts and background mode are blocked. HTTP/SSE is supported; WebSocket is disabled in the client.
- Codex sign-in via ChatGPT is routed to the ChatGPT backend by the `ChatGPT-Account-Id` header;
  requests with an API key keep using the OpenAI API. Token refresh is handled by the client.
- The proxy listens on `127.0.0.1` by default. Logs contain labels and counters, never values.
- This is a filter for model requests, not a network sandbox: separate tool/MCP calls and telemetry
  don't pass through it automatically. Protection boundaries — in the [agent guide](agents.md) (in Russian).

## Quality evaluation

Benchmark, synthetic audit and training CLI reports contain aggregate metrics by default.
Detailed output requires `--include-sensitive` and a destination under `.cache/` or
`private-reports/`; files use owner-only permissions. Details can contain original values,
case IDs and local paths. Never publish them for real documents. Report comparison requires
these private detailed inputs; its output is aggregate unless explicitly saved with that flag.

NER inference requires a complete local native DeBERTa GLiNER2 snapshot with safetensors.
Known model IDs use only the pinned project cache, prepared explicitly with
`uv run python scripts/download_benchmark_models.py --model pii`. Other models require a
local path in `PII_GUARD_NER_MODEL`; custom architectures and dynamic Python mappings are refused.

Explicit sensitive string fields remain masked inside structured tool arguments and metadata.
Sensitive numeric fields return 422 before upstream, preserving JSON type safety; malformed JSON
function arguments return 400. Ordinary numeric fields, booleans and null retain their types.
Schemas that reference a shared definition from a sensitive property return 422 because
the referenced defaults/examples cannot safely inherit that property's privacy context.

Research notes (in Russian):

- [Compact local model benchmark on RU/EN/PL](local-model-benchmark.md): a new synthetic set, offline benchmark, mask boundary and resource metrics.
- [Sensitive-categories experiment](sensitive-schema-experiment.md): extending the schema without fine-tuning and its effect on over-masking.
- [Small local LoRA pilot](local-training-pilot.md): synthetic train/validation/test, training limits, adapter and regression checks.
- [Separate sensitive pass](dual-sensitive-pass.md): keeping the original findings on one model and the cost of extra masks.
- [Context fine-tuning](context-training-pilot.md): neutral negative examples and keeping names on a new synthetic test.
- [Fixing missed names and secrets](repair-training-pilot.md): protected base pass, aligned training schema and regression checks.

Extended audit of 14 November 2026: [261 synthetic scenarios, results and limitations found](audit-2026-11-14.md).
The set separately checks unusual documents, Unicode, secrets, false positives and file formats;
the rerun commands are in the report.
After fixes the deterministic layer hides 221/269 values (82.2%) of this set:
[current measurements, extra regressions and remaining misses](audit-2026-11-14-followup.md).
With local `gemma4:e2b` and the extra sensitive pass — 258/269 (95.9%);
on a separate set — 20/27 (74.1%). Indirect identifiers were not hidden in either
set (0/7); the main set's aggregate does not guarantee protection of complex free-form statements.
Compared with `PII_GUARD_LLM_SENSITIVE=0`, the extra pass closed 1 and 4 more values
respectively, with no new misses or extra masks in these runs; total detection time grew
1.63× and 2.06×.

```bash
uv run pii-guard eval                       # examples/eval/cases.jsonl
PII_GUARD_LLM=1 uv run pii-guard eval       # the same with the LLM layer
```

35 made-up cases (ru, uk, en, de, fr, es, it, pl, transliteration, logs, code, CSV) with labels:
`pii` — what must be masked, `keep` — what must stay readable (cities, companies, versions,
identifiers in code). The report shows recall per label, leaks and over-masking: both are errors,
because an extra mask distorts the meaning of the text sent to the cloud. Model quotes not found
verbatim in the text (transliteration, different case, a differently formatted number) are matched
approximately and sent to review instead of being masked silently.

## Which model to use

`pii-guard eval` on an RTX 2070 Mobile (8 GB), November 2026. "Core PII" — 73 items of the original
set (names, addresses, dates, numbers, secrets); "indirect" — 8 descriptions of a person without
a name (label OTHER). The sample is small: a difference of 1–2 items is noise.

| Model | Core PII | Indirect | Over-masking | Time per case |
|---|---|---|---|---|
| `gemma4:e2b` | 96% (70/73) | 0/8 | 4 cities in addresses, similar negatives untouched | 0.8 s |
| `gemma4:e4b` | 96% (70/73) | 0/2 (on the original set) | 3 cities in addresses | 4.7 s |
| `gemma4:12b-it-qat` | 97% (71/73) | 5/8 | 4 cities in addresses, similar negatives untouched | 5.5 s |

Recommendation:

- **Proxy (live chat)** — `gemma4:e2b`: under a second of latency, same core PII recall.
- **Documents via CLI** — `gemma4:12b-it-qat`: 7× slower, but the only tested model that
  catches indirect identifiers. On 8 GB VRAM it partly runs on the CPU.

```bash
PII_GUARD_LLM=1 uv run pii-guard serve                                              # e2b
PII_GUARD_LLM=1 PII_GUARD_OLLAMA_MODEL=gemma4:12b-it-qat uv run pii-guard mask contract.pdf
```

Before changing the model or the prompt, run `pii-guard eval` before and after.

## Cloud models

Ollama serves cloud models (`gemma4:31b-cloud` etc.) through the same local address, so a single
typo in a model name would send unmasked text to the cloud. That's why `scan`, `mask` and `serve`
refuse to work with a cloud model or a non-local `PII_GUARD_OLLAMA_URL`
(override — `PII_GUARD_ALLOW_REMOTE_LLM=1`, deliberately). `eval` is allowed with a warning: the set
is made up. Cloud models don't support structured outputs; they need `PII_GUARD_LLM_STRUCTURED=0`
(JSON is requested in the prompt and parsed tolerantly).

## Limitations

- **Indirect identifiers** ("the only dentist in village N", "the new chief accountant of
  company X") are the weakest category. Regex and NER don't see them, and small local models
  catch them poorly: gemma4 e2b and e4b found 0 of 2; a prompt with a definition and examples gave
  e2b only 1 of 8 but dropped recall on names and dates (96% → 93%) and was rolled back. The current
  result is in `pii-guard eval` (label OTHER). Check such phrases yourself.
- Detectors don't know context beyond a chunk (~2500 characters): a description of a person spread
  across a long document may not look identifying piece by piece.
- Images and scanned PDFs without a text layer are not checked (blocked in the proxy).

## Allowlist / denylist

```text
# allowlist.txt: never mask
Acme GmbH
# denylist.txt: always mask, optional label prefix
PERSON:Zork42
```

Paths are set via `PII_GUARD_ALLOWLIST` / `PII_GUARD_DENYLIST`. Both files are in `.gitignore`.

## Settings

All variables with descriptions are in [`.env.example`](../.env.example). Invalid values are validated at startup and stop the launch with a clear error.

## Structure

```
src/pii_guard/
  detectors/   regex + validators, GLiNER2 NER, LLM (Ollama), chunking
  engine/      pipeline, span merging, allow/deny lists, LRU+TTL cache
  documents/   file loading, table masking
  proxy/       Starlette app, Anthropic/OpenAI adapters, SSE
  vault.py     placeholders, unmask, streaming unmask
  service.py   text/document masking + review step
  cli.py       scan/mask/unmask/serve commands
```
