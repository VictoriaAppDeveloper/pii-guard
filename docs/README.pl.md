<div align="center">

<img src="assets/logo.svg" alt="Logo PII Guard" width="112">

# PII Guard

**Maskuje dane osobowe lokalnie — zanim tekst trafi do chmurowego LLM.**

<p>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/platform-Linux-555?style=flat-square" alt="Linux">
  <img src="https://img.shields.io/badge/tests-872%20passing-2EA44F?style=flat-square" alt="872 testów przechodzi">
  <img src="https://img.shields.io/badge/mypy-strict-1F5082?style=flat-square" alt="mypy strict">
  <img src="https://img.shields.io/badge/runs-100%25%20local-6366F1?style=flat-square" alt="Działa w pełni lokalnie">
</p>

<a href="#-szybki-start">Szybki start</a> ·
<a href="#-instalacja-globalna">Instalacja globalna</a> ·
<a href="#-wymiana-modeli">Wymiana modeli</a> ·
<a href="#-języki">Języki</a> ·
<a href="../README.md">🇬🇧 English</a> ·
<a href="README.ru.md">Русский</a>

</div>

---

## ✨ Co robi

PII Guard działa pomiędzy Tobą a modelem. Imiona i nazwiska, adresy e-mail, numery telefonów,
dokumentów i kart oraz klucze API są zastępowane placeholderami w postaci
`[PERSON_3f9a1c7d90b4e268]` **na Twoim komputerze**. Model w chmurze widzi tylko placeholdery,
a w odpowiedzi prawdziwe wartości są przywracane — również przy streamingu.

```
tekst ─► regex + sumy kontrolne ─┐
      ─► NER (GLiNER2)  ─────────┼─► scalenie ─► maska ─► LLM w chmurze ─► odmaskowanie ─► Ty
      ─► lokalny LLM (Ollama) ───┘
```

- 🤖 **Współpracuje z agentami** — jedno polecenie uruchamia Claude Code lub Codex CLI za filtrem
- 🔌 **Proxy HTTP** dla Anthropic Messages API oraz OpenAI Chat Completions / Responses API
- 📄 **CLI dla plików** — tekst, kod, logi, PDF, DOCX, CSV/TSV, XLSX
- 🔒 **Fail-closed** — wątpliwe wyniki są maskowane; jeśli lokalny LLM jest niedostępny, żądanie nie zostaje wysłane
- 🧪 **Zmierzone, a nie obiecane** — audyt na 261 scenariuszach: kompletność **82%** bez LLM, **96%** z lokalnym LLM

> PII Guard zmniejsza ryzyko, ale nie daje gwarancji. Pośrednie identyfikatory („jedyny chirurg
> w mieście N”) to najsłabsza kategoria — takie teksty sprawdzaj samodzielnie.

## 🚀 Szybki start

**Wymagania:** Python 3.11+, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com).

```bash
git clone https://github.com/VictoriaAppDeveloper/pii-guard.git
cd pii-guard
ollama pull gemma4:e2b       # domyślny model lokalny

./pii claude                 # Claude Code za filtrem
./pii codex                  # albo Codex CLI
```

Jedno polecenie sprawdza model lokalny, uruchamia filtr na wolnym porcie i otwiera agenta;
po wyjściu filtr się zatrzymuje. Działa zwykłe logowanie do konta agenta — osobny klucz API
nie jest potrzebny. Parametry agenta podaje się po `--`: `./pii claude -- --model sonnet`.

**CLI i proxy:**

```bash
./pii scan report.pdf                    # pokaż, co zostanie zamaskowane
./pii mask clients.xlsx -o masked.csv    # zamaskuj plik
cat answer.txt | ./pii unmask -          # przywróć wartości w odpowiedzi modelu
PII_GUARD_LLM=1 ./pii serve              # proxy na http://127.0.0.1:8787
```

Opcjonalna warstwa NER (~1 GB, CPU): `uv sync --extra ner`, następnie jawne pobranie
przypiętego snapshotu: `uv run python scripts/download_benchmark_models.py --model pii`
i `PII_GUARD_NER=1`. Rozpoznawanie działa lokalnie; dowolne Hub ID i kod modeli są blokowane.

## 🌍 Instalacja globalna

Polecenie `pii` z dowolnego folderu — agent pracuje w bieżącym katalogu:

```bash
cd pii-guard && uv sync
ln -s "$PWD/.venv/bin/pii-guard" ~/.local/bin/pii    # ~/.local/bin musi być w PATH

pii claude
pii scan ~/Documents/contract.pdf
```

Link wskazuje na ten folder: po przeniesieniu projektu utwórz go ponownie.

## 💻 Obsługiwane systemy

| System | Status |
|---|---|
| 🐧 Linux | ✅ Obsługiwany i przetestowany |
| 🍎 macOS | 🟡 Przewidziany, jeszcze nie przetestowany |
| 🪟 Windows | ⚠️ Nieprzetestowany — zalecany WSL |

## 🔄 Wymiana modeli

Każda warstwa wykrywania jest wymienna — model zmienia się jedną zmienną środowiskową,
bez zmian w kodzie:

| Warstwa | Zmienna | Domyślnie |
|---|---|---|
| Lokalny LLM | `PII_GUARD_OLLAMA_MODEL` | `gemma4:e2b` — dowolny model z Ollama |
| NER | `PII_GUARD_NER_MODEL` | `fastino/gliner2-privacy-filter-PII-multi` |
| Adres Ollama | `PII_GUARD_OLLAMA_URL` | `http://127.0.0.1:11434` |

```bash
# Cięższy model do dokumentów: wolniejszy, ale wykrywa pośrednie identyfikatory
PII_GUARD_LLM=1 PII_GUARD_OLLAMA_MODEL=gemma4:12b-it-qat ./pii mask contract.pdf
```

Pomiar na RTX 2070 Mobile (8 GB):

| Model | Kompletność (podstawowe dane osobowe) | Czas na przypadek | Zastosowanie |
|---|---|---|---|
| `gemma4:e2b` | 96% | 0,8 s | czat na żywo, agenci |
| `gemma4:12b-it-qat` | 97% | 5,5 s | dokumenty |

🛡️ **Zabezpieczenie:** modele chmurowe i nielokalne adresy Ollama są domyślnie blokowane —
literówka w nazwie modelu nie wyśle niezamaskowanego tekstu do chmury.
Przed zmianą modelu i po niej uruchom `./pii eval` i porównaj wyniki.
Wszystkie ustawienia — w [`.env.example`](../.env.example).

## 🗣️ Języki

| Warstwa | Języki |
|---|---|
| Regex + sumy kontrolne (e-mail, telefony, karty, IBAN, numery dokumentów, klucze) | dowolne |
| NER | oficjalnie en, fr, es, de, it, pt, nl |
| Lokalny LLM | te, które zna model |

**Przetestowano na:** 🇵🇱 polskim · 🇬🇧 angielskim · rosyjskim (benchmark modeli), a także
🇺🇦 ukraińskim, 🇩🇪 niemieckim, 🇫🇷 francuskim, 🇪🇸 hiszpańskim, 🇮🇹 włoskim i transliteracji
w oznaczonym zestawie ewaluacyjnym. Wszystkie dane testowe są fikcyjne.

## 📚 Więcej

- [Dokumentacja szczegółowa](reference.md) (po angielsku) — jak działają warstwy, proxy, wybór modelu, ograniczenia, listy allow/deny
- Notatki badawcze i instrukcja dla agentów są po rosyjsku: [podłączenie Claude Code i Codex](agents.md),
  [benchmark modeli lokalnych](local-model-benchmark.md), [audyt na 261 scenariuszach](audit-2026-11-14.md)
  i [wyniki po poprawkach](audit-2026-11-14-followup.md)

## 🛠️ Rozwój

```bash
uv sync
uv run python scripts/install_gitleaks.py  # pobranie skanera do .cache/ z weryfikacją SHA-256
uv run pre-commit install
uv run ruff check && uv run mypy && uv run pytest
```

Zasady publikacji i zgłaszania podatności: [Security](../SECURITY.md).
