"""Load files into plain text or tables. Formats: text/code/logs, PDF, DOCX, CSV/TSV, XLSX."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path

MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_TABLE_ROWS = 200_000
TABLE_SUFFIXES = {".csv", ".tsv", ".xlsx"}
PDF_MAGIC = b"%PDF-"
ZIP_MAGIC = b"PK\x03\x04"

Rows = list[list[str]]


class UnsupportedFileError(ValueError):
    """The file is too large, of an unknown type, or its content does not match its type."""


@dataclass(slots=True)
class Document:
    """Either `text` (free text) or `sheets` (name → rows; first row is the header)."""

    text: str = ""
    sheets: dict[str, Rows] = field(default_factory=dict)

    @property
    def is_table(self) -> bool:
        return bool(self.sheets)


def load(path: Path) -> Document:
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        raise UnsupportedFileError(f"{path.name}: {size} bytes exceeds the {MAX_FILE_BYTES} limit")
    suffix = path.suffix.lower()
    with path.open("rb") as fh:
        head = fh.read(8)
    if suffix == ".pdf":
        _expect(head, PDF_MAGIC, path)
        return Document(text=_pdf(path))
    if suffix in {".docx", ".xlsx"}:
        _expect(head, ZIP_MAGIC, path)
        return Document(text=_docx(path)) if suffix == ".docx" else Document(sheets=_xlsx(path))
    data = path.read_bytes()
    if b"\x00" in data[:4096]:
        raise UnsupportedFileError(f"{path.name}: looks binary, refusing to treat it as text")
    text = data.decode("utf-8", errors="replace")
    if suffix in {".csv", ".tsv"}:
        return Document(sheets={path.stem: _csv(text, "\t" if suffix == ".tsv" else None)})
    return Document(text=text)


def _expect(head: bytes, magic: bytes, path: Path) -> None:
    """Trust the signature, not the extension."""
    if not head.startswith(magic):
        raise UnsupportedFileError(f"{path.name}: content does not match its extension")


def _pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(path)
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


def _docx(path: Path) -> str:
    from docx import Document as DocxDocument

    doc = DocxDocument(str(path))
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        parts.extend("\t".join(cell.text for cell in row.cells) for row in table.rows)
    return "\n".join(parts)


def _csv(text: str, delimiter: str | None) -> Rows:
    if delimiter is None:
        try:
            delimiter = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|").delimiter
        except csv.Error:
            delimiter = ","
    rows: Rows = []
    for row in csv.reader(io.StringIO(text), delimiter=delimiter):
        rows.append(row)
        if len(rows) >= MAX_TABLE_ROWS:
            break
    return rows


def _xlsx(path: Path) -> dict[str, Rows]:
    from openpyxl import load_workbook

    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        sheets: dict[str, Rows] = {}
        for ws in wb.worksheets:
            rows: Rows = []
            for row in ws.iter_rows(values_only=True, max_row=MAX_TABLE_ROWS):
                rows.append(["" if v is None else str(v) for v in row])
            sheets[ws.title] = rows
        return sheets
    finally:
        wb.close()
