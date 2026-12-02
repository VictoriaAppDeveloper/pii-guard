from __future__ import annotations

from pathlib import Path

import pytest
from openpyxl import Workbook

from pii_guard.documents.extract import UnsupportedFileError, load
from pii_guard.engine.pipeline import Pipeline
from pii_guard.service import mask_document
from pii_guard.vault import Vault

CSV = "Фамилия;Город;Email;Сумма\nТестова;Берлин;t.testova@example.com;100\nПримеров;Рим;p@example.net;200\n"


def test_csv_column_hints_and_cells(tmp_path: Path, pipeline: Pipeline) -> None:
    path = tmp_path / "clients.csv"
    path.write_text(CSV, encoding="utf-8")
    vault = Vault()
    result = mask_document(pipeline, vault, load(path))
    lines = result.text.strip().split("\n")
    assert lines[0] == "Фамилия,Город,Email,Сумма"
    assert "Тестова" not in result.text and "Примеров" not in result.text
    assert "example.com" not in result.text
    assert all(len(line.split(",")) == 4 for line in lines)
    assert "Берлин" in result.text  # city column is not a hint
    assert "Тестова" in vault.unmask(result.text)


def test_xlsx(tmp_path: Path, pipeline: Pipeline) -> None:
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "people"
    ws.append(["Name", "Phone"])
    ws.append(["Erika Mustermann", "+49 30 901820"])
    path = tmp_path / "people.xlsx"
    wb.save(path)
    result = mask_document(pipeline, Vault(), load(path))
    assert "901820" not in result.text
    assert "Erika" not in result.text  # weak "Name" hint masks via fail-closed review


def test_xlsx_masks_sheet_titles_and_hidden_sheet_cells(tmp_path: Path, pipeline: Pipeline) -> None:
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "sheet.test@example.com"
    ws.append(["Email", "City"])
    ws.append(["sheet.test@example.com", "Berlin"])
    hidden = wb.create_sheet("Hidden")
    hidden.sheet_state = "hidden"
    hidden.append(["Email"])
    hidden.append(["hidden.test@example.com"])
    path = tmp_path / "people.xlsx"
    wb.save(path)
    wb.close()
    vault = Vault()
    result = mask_document(pipeline, vault, load(path))
    assert "sheet.test@example.com" not in result.text
    assert "hidden.test@example.com" not in result.text
    assert "### Sheet: [EMAIL_" in result.text
    assert "Berlin" in result.text
    assert vault.unmask(result.text).count("sheet.test@example.com") == 2
    assert "hidden.test@example.com" in vault.unmask(result.text)


def test_rejects_mismatched_signature(tmp_path: Path) -> None:
    path = tmp_path / "fake.pdf"
    path.write_text("not a pdf", encoding="utf-8")
    with pytest.raises(UnsupportedFileError):
        load(path)


def test_rejects_binary_text(tmp_path: Path) -> None:
    path = tmp_path / "blob.txt"
    path.write_bytes(b"abc\x00def")
    with pytest.raises(UnsupportedFileError):
        load(path)
