"""Exercise file extraction and masking using generated, disposable documents.

Leaks in returned text and content omitted by extraction are reported separately.
No original file is sent anywhere. A missing field is data loss, not an output leak.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from openpyxl import Workbook
from openpyxl.comments import Comment
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from pii_guard.config import Settings
from pii_guard.documents.extract import load
from pii_guard.documents.tables import serialize
from pii_guard.engine.pipeline import Pipeline
from pii_guard.service import mask_document
from pii_guard.vault import Vault

EMAIL = "format.audit@example.com"
HEADER_EMAIL = "header.audit@example.com"
FOOTER_EMAIL = "footer.audit@example.com"
COMMENT_EMAIL = "comment.audit@example.com"


def make_files(directory: Path) -> list[tuple[Path, list[str], list[str]]]:
    files: list[tuple[Path, list[str], list[str]]] = []
    for extension in ("txt", "log", "json", "csv", "tsv"):
        path = directory / f"contact.{extension}"
        if extension in {"csv", "tsv"}:
            sep = "," if extension == "csv" else "\t"
            text = f"Email{sep}City\n{EMAIL}{sep}Berlin\n"
        else:
            text = json.dumps({"email": EMAIL, "city": "Berlin"})
        path.write_text(text, encoding="utf-8")
        files.append((path, [EMAIL], ["Berlin"]))

    path = directory / "report.docx"
    doc = DocxDocument()
    doc.add_paragraph(f"Contact: {EMAIL}. City: Berlin.")
    doc.sections[0].header.paragraphs[0].text = HEADER_EMAIL
    doc.sections[0].footer.paragraphs[0].text = FOOTER_EMAIL
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Email", "City"
    table.cell(1, 0).text, table.cell(1, 1).text = EMAIL, "Berlin"
    doc.save(str(path))
    files.append((path, [EMAIL, HEADER_EMAIL, FOOTER_EMAIL], ["Berlin"]))

    path = directory / "contacts.xlsx"
    wb = Workbook()
    sheet = wb.active
    assert sheet is not None  # noqa: S101 - Workbook creates a default sheet.
    sheet.title = EMAIL  # Sheet titles are copied into multi-sheet output.
    sheet.append(["Email", "City"])
    sheet.append([EMAIL, "Berlin"])
    sheet["A2"].comment = Comment(COMMENT_EMAIL, "Synthetic author")
    hidden = wb.create_sheet("Hidden")
    hidden.sheet_state = "hidden"
    hidden.append(["Email"])
    hidden.append([HEADER_EMAIL])
    formula = wb.create_sheet("Formula")
    formula.append(["Email"])
    formula.append([f'="{FOOTER_EMAIL}"'])
    wb.save(path)
    wb.close()
    files.append((path, [EMAIL, HEADER_EMAIL, FOOTER_EMAIL, COMMENT_EMAIL], ["Berlin"]))

    path = directory / "product.csv"
    path.write_text("Product name,filename,City\nTest Widget,readme.txt,Berlin\n", encoding="utf-8")
    files.append((path, [], ["Test Widget", "readme.txt", "Berlin"]))
    path = directory / "multiline.csv"
    path.write_text(f'Email,Note\n{EMAIL},"Line one\nLine two"\n', encoding="utf-8")
    files.append((path, [EMAIL], ["Line one", "Line two"]))
    path = directory / "contacts-utf16.csv"
    path.write_text(f"Email,City\n{EMAIL},Berlin\n", encoding="utf-16")
    files.append((path, [EMAIL], ["Berlin"]))

    for blank in (False, True):
        path = directory / ("image-only-standin.pdf" if blank else "contact.pdf")
        writer = PdfWriter()
        page = writer.add_blank_page(width=600, height=800)
        if not blank:
            font = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
            )
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 20 700 Td ({EMAIL} Berlin) Tj ET".encode("ascii"))
            page[NameObject("/Contents")] = stream
        writer.write(path)
        writer.close()
        files.append((path, [] if blank else [EMAIL], [] if blank else ["Berlin"]))
    return files


def inspect(path: Path, pii: list[str], keep: list[str], pipeline: Pipeline) -> dict[str, Any]:
    try:
        document = load(path)
        extracted = document.text or "\n".join(f"{name}\n{serialize(rows)}" for name, rows in document.sheets.items())
        result = mask_document(pipeline, Vault(), document)
    except Exception as exc:
        return {"file": path.name, "blocked": f"{type(exc).__name__}: {exc}"}
    return {
        "file": path.name,
        "leaks": [value for value in pii if value in result.text],
        "omitted_by_extractor": [value for value in pii if value not in extracted],
        "keep_missing": [value for value in keep if value not in result.text],
        "empty_output": not result.text.strip(),
        "output": result.text,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pipeline = Pipeline(Settings())
    with tempfile.TemporaryDirectory(prefix="pii-synthetic-") as directory:
        results = [inspect(path, pii, keep, pipeline) for path, pii, keep in make_files(Path(directory))]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for result in results:
        print(json.dumps({k: v for k, v in result.items() if k != "output"}, ensure_ascii=False))
    return int(any(r.get("leaks") or r.get("keep_missing") for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
