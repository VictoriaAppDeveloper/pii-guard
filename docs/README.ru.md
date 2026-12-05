<div align="center">

<img src="assets/logo.svg" alt="Логотип PII Guard" width="112">

# PII Guard

**Маскирует персональные данные локально — до того, как текст попадёт в облачную LLM.**

<p>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/platform-Linux-555?style=flat-square" alt="Linux">
  <img src="https://img.shields.io/badge/tests-872%20passing-2EA44F?style=flat-square" alt="872 тестов проходят">
  <img src="https://img.shields.io/badge/mypy-strict-1F5082?style=flat-square" alt="mypy strict">
  <img src="https://img.shields.io/badge/runs-100%25%20local-6366F1?style=flat-square" alt="Работает полностью локально">
</p>

<a href="#-быстрый-старт">Быстрый старт</a> ·
<a href="#-глобальная-установка">Глобальная установка</a> ·
<a href="#-замена-моделей">Замена моделей</a> ·
<a href="#-языки">Языки</a> ·
<a href="../README.md">🇬🇧 English</a> ·
<a href="README.pl.md">🇵🇱 Polski</a>

</div>

---

## ✨ Что делает

PII Guard стоит между тобой и моделью. Имена, email, телефоны, номера документов и карт,
API-ключи заменяются плейсхолдерами вида `[PERSON_3f9a1c7d90b4e268]` **на твоём компьютере**.
Облачная модель видит только плейсхолдеры, а в ответе реальные значения восстанавливаются —
в том числе при стриминге.

```
текст ─► regex + контрольные суммы ─┐
      ─► NER (GLiNER2)  ────────────┼─► слияние ─► маска ─► облачная LLM ─► раскрытие ─► ты
      ─► локальная LLM (Ollama) ────┘
```

- 🤖 **Работает с агентами** — одна команда запускает Claude Code или Codex CLI за фильтром
- 🔌 **HTTP-прокси** для Anthropic Messages API и OpenAI Chat Completions / Responses API
- 📄 **CLI для файлов** — текст, код, логи, PDF, DOCX, CSV/TSV, XLSX
- 🔒 **Fail-closed** — спорные находки маскируются; если локальная LLM недоступна, запрос не уходит
- 🧪 **Измерено, а не обещано** — аудит на 261 сценарии: полнота **82%** без LLM, **96%** с локальной LLM

> PII Guard снижает риск, но не гарантирует защиту. Косвенные идентификаторы («единственный
> хирург в городе N») — самая слабая категория, такие тексты проверяй глазами.

## 🚀 Быстрый старт

**Нужны:** Python 3.11+, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com).

```bash
git clone https://github.com/VictoriaAppDeveloper/pii-guard.git
cd pii-guard
ollama pull gemma4:e2b       # локальная модель по умолчанию

./pii claude                 # Claude Code за фильтром
./pii codex                  # или Codex CLI
```

Одна команда проверяет локальную модель, запускает фильтр на свободном порту и открывает агента;
после выхода фильтр останавливается. Работает обычный вход в аккаунт агента — отдельный
API-ключ не нужен. Параметры агента — после `--`: `./pii claude -- --model sonnet`.

**CLI и прокси:**

```bash
./pii scan report.pdf                    # показать, что будет замаскировано
./pii mask clients.xlsx -o masked.csv    # замаскировать файл
cat answer.txt | ./pii unmask -          # вернуть значения в ответ модели
PII_GUARD_LLM=1 ./pii serve              # прокси на http://127.0.0.1:8787
```

Дополнительный слой NER (~1 ГБ, CPU): `uv sync --extra ner`, затем явная загрузка
закреплённого snapshot командой `uv run python scripts/download_benchmark_models.py --model pii`
и `PII_GUARD_NER=1`. Распознавание работает локально; произвольные Hub ID и код моделей запрещены.

## 🌍 Глобальная установка

Команда `pii` из любой папки — агент работает в текущей директории:

```bash
cd pii-guard && uv sync
ln -s "$PWD/.venv/bin/pii-guard" ~/.local/bin/pii    # ~/.local/bin должен быть в PATH

pii claude
pii scan ~/Documents/contract.pdf
```

Ссылка указывает на эту папку: если перенесёшь проект, создай ссылку заново.

## 💻 Поддерживаемые ОС

| ОС | Статус |
|---|---|
| 🐧 Linux | ✅ Поддерживается и протестирован |
| 🍎 macOS | 🟡 Рассчитан, но пока не проверен |
| 🪟 Windows | ⚠️ Не проверен — рекомендуется WSL |

## 🔄 Замена моделей

Каждый слой обнаружения заменяемый — модель меняется одной переменной окружения,
без правки кода:

| Слой | Переменная | По умолчанию |
|---|---|---|
| Локальная LLM | `PII_GUARD_OLLAMA_MODEL` | `gemma4:e2b` — любая модель из Ollama |
| NER | `PII_GUARD_NER_MODEL` | `fastino/gliner2-privacy-filter-PII-multi` |
| Адрес Ollama | `PII_GUARD_OLLAMA_URL` | `http://127.0.0.1:11434` |

```bash
# Модель потяжелее для документов: медленнее, но ловит косвенные идентификаторы
PII_GUARD_LLM=1 PII_GUARD_OLLAMA_MODEL=gemma4:12b-it-qat ./pii mask contract.pdf
```

Замер на RTX 2070 Mobile (8 ГБ):

| Модель | Полнота по основным ПД | Время на кейс | Для чего |
|---|---|---|---|
| `gemma4:e2b` | 96% | 0,8 с | живой чат, агенты |
| `gemma4:12b-it-qat` | 97% | 5,5 с | документы |

🛡️ **Страховка:** облачные модели и нелокальные адреса Ollama по умолчанию запрещены —
опечатка в имени модели не отправит незамаскированный текст в облако.
Перед сменой модели и после запускай `./pii eval` и сравнивай.
Все настройки — в [`.env.example`](../.env.example).

## 🗣️ Языки

| Слой | Языки |
|---|---|
| Regex + контрольные суммы (email, телефоны, карты, IBAN, номера документов, ключи) | любые |
| NER | официально en, fr, es, de, it, pt, nl |
| Локальная LLM | те, что знает модель |

**Протестировано на:** русском · 🇬🇧 английском · 🇵🇱 польском (бенчмарк моделей), а также
🇺🇦 украинском, 🇩🇪 немецком, 🇫🇷 французском, 🇪🇸 испанском, 🇮🇹 итальянском и транслите в размеченном
eval-наборе. Все тестовые данные выдуманы.

## 📚 Подробнее

- [Справочник](reference.ru.md) — как устроены слои, прокси, выбор модели, ограничения, allow/deny-списки
- [Подключение Claude Code и Codex](agents.md)
- [Бенчмарк локальных моделей (RU/EN/PL)](local-model-benchmark.md)
- [Аудит на 261 сценарии](audit-2026-11-14.md) и [результаты после правок](audit-2026-11-14-followup.md)

## 🛠️ Разработка

```bash
uv sync
uv run python scripts/install_gitleaks.py  # загрузка сканера в .cache/ с проверкой SHA-256
uv run pre-commit install
uv run ruff check && uv run mypy && uv run pytest
```

Правила публикации и сообщения об уязвимостях — в [Security](../SECURITY.md).
