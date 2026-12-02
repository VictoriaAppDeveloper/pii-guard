"""Table masking: column-header hints plus per-cell detection on the serialized table."""

from __future__ import annotations

import re
from collections.abc import Callable

from pii_guard.documents.extract import Rows
from pii_guard.types import Decision, Finding, Label

HEADER_SCORE = 0.95
WEAK_HEADER_SCORE = 0.6
CELL_SEP = "\t"
ROW_SEP = "\n"

# Column titles in several languages. Weak hints ("name") go to review: "product name".
HEADER_HINTS: tuple[tuple[str, Label, float], ...] = (
    (
        r"first.?name|last.?name|surname|full.?name|vorname|nachname|pr[eé]nom|apellido|"
        r"имя|фамилия|отчество|фио|ім'я|прізвище",
        Label.PERSON,
        HEADER_SCORE,
    ),
    (r"e-?mail|почта|courriel|correo", Label.EMAIL, HEADER_SCORE),
    (r"phone|mobile|tel\b|telefon|t[eé]l[eé]phone|tel[eé]fono|телефон", Label.PHONE, HEADER_SCORE),
    (r"address|street|adresse|direcci[oó]n|адрес|улица", Label.ADDRESS, HEADER_SCORE),
    (r"birth|dob|geburts|naissance|nacimiento|рождени", Label.DATE, HEADER_SCORE),
    (r"passport|pass\b|ssn|national.?id|tax.?id|steuer|инн|снилс|паспорт", Label.GOV_ID, HEADER_SCORE),
    (r"iban|card|bank|счёт|счет|карта", Label.FINANCIAL, HEADER_SCORE),
    (r"\bip\b|ip.?addr", Label.IP, HEADER_SCORE),
    (r"login|user.?name|логин", Label.USERNAME, HEADER_SCORE),
    (r"password|пароль|token|secret", Label.SECRET, HEADER_SCORE),
    (r"\bname\b|\bnom\b|\bnombre\b|название|клиент|client|customer", Label.PERSON, WEAK_HEADER_SCORE),
)
_COMPILED = tuple((re.compile(p, re.IGNORECASE), label, score) for p, label, score in HEADER_HINTS)
NON_PERSON_NAME = re.compile(
    r"(?i)^(?:product|file|table|column|field|package|project)[ _-]?name$|^название (?:товара|файла)$"
)


def serialize(rows: Rows) -> str:
    """Cells may not contain separators; they are flattened to spaces."""
    return ROW_SEP.join(CELL_SEP.join(c.replace(CELL_SEP, " ").replace(ROW_SEP, " ") for c in row) for row in rows)


def deserialize(text: str) -> Rows:
    return [line.split(CELL_SEP) for line in text.split(ROW_SEP)]


def column_hints(header: list[str]) -> dict[int, tuple[Label, float]]:
    hints: dict[int, tuple[Label, float]] = {}
    for idx, title in enumerate(header):
        if NON_PERSON_NAME.fullmatch(title.strip()):
            continue
        for regex, label, score in _COMPILED:
            if regex.search(title):
                hints[idx] = (label, score)
                break
    return hints


def header_findings(
    text: str, hints: dict[int, tuple[Label, float]], decide: Callable[[float], Decision]
) -> list[Finding]:
    """Findings for whole cells in hinted columns (header row excluded)."""
    found: list[Finding] = []
    pos = 0
    for row_idx, line in enumerate(text.split(ROW_SEP)):
        cell_pos = pos
        for col_idx, cell in enumerate(line.split(CELL_SEP)):
            hint = hints.get(col_idx)
            if row_idx > 0 and hint is not None and cell.strip():
                label, score = hint
                found.append(
                    Finding(
                        cell_pos, cell_pos + len(cell), label, score, cell, decide(score), {"column"}, "column header"
                    )
                )
            cell_pos += len(cell) + len(CELL_SEP)
        pos += len(line) + len(ROW_SEP)
    return found


def split_on_cells(findings: list[Finding], text: str) -> list[Finding]:
    """A finding must never swallow a separator, or masking would merge cells."""
    result: list[Finding] = []
    for f in findings:
        start = f.start
        for m in re.finditer(r"[\t\n]", text[f.start : f.end]):
            end = f.start + m.start()
            if end > start:
                result.append(_piece(f, start, end, text))
            start = f.start + m.end()
        if f.end > start:
            result.append(_piece(f, start, f.end, text))
    return result


def _piece(f: Finding, start: int, end: int, text: str) -> Finding:
    return Finding(start, end, f.label, f.score, text[start:end], f.decision, set(f.sources), f.reason)
