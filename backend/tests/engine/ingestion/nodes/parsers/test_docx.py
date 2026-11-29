"""DOCX parser：python-docx 顺序遍历、代码字体、表格与图片。"""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

from docx import Document

from app.engine.ingestion.ir import load_ir
from app.engine.ingestion.nodes.parsers.docx import parse_docx

_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Y9Z0YwAAAAASUVORK5CYII="
)


def _make_docx(path: Path) -> None:
    document = Document()
    document.add_heading("第 1 章", level=1)
    document.add_heading("1.1 小节", level=2)
    document.add_paragraph("正文")
    code = document.add_paragraph()
    code.add_run("print(1)").font.name = "Consolas"

    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "a"
    table.cell(0, 1).text = "b"
    table.cell(1, 0).text = "1"
    table.cell(1, 1).text = "2"
    document.add_picture(BytesIO(_PNG))
    document.save(path)


def test_docx_extracts_headings_code_table_and_image(upload_dir, work_dir, parser_state) -> None:
    path = upload_dir / "a.docx"
    _make_docx(path)

    out = parse_docx(parser_state(upload_dir, work_dir, [path]))

    assert out["results"][0]["status"] == "ok"
    document = load_ir(Path(out["ir_paths"][0]))
    blocks = document.blocks
    assert [block.block_type for block in blocks] == ["title", "title", "paragraph", "code", "table", "image"]
    assert blocks[0].text == "第 1 章"
    assert blocks[1].level == 2
    assert blocks[3].text == "print(1)"
    assert blocks[4].meta["format"] == "markdown"
    assert "| a | b |" in blocks[4].text
    assert blocks[5].asset_refs
    asset = document.assets[blocks[5].asset_refs[0]]
    assert asset.uri.startswith("assets/")
    assert (work_dir / document.doc_id / asset.uri).is_file()


def test_docx_merged_table_falls_back_to_text(upload_dir, work_dir, parser_state) -> None:
    path = upload_dir / "a.docx"
    document = Document()
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "合并"
    table.cell(0, 1).text = "x"
    table.cell(1, 0).text = "1"
    table.cell(1, 1).text = "2"
    table.cell(0, 0).merge(table.cell(0, 1))
    document.save(path)

    out = parse_docx(parser_state(upload_dir, work_dir, [path]))

    parsed = load_ir(Path(out["ir_paths"][0]))
    table_block = next(block for block in parsed.blocks if block.block_type == "table")
    assert table_block.meta["format"] == "text"
    assert table_block.meta["warning"] == "merged_or_nested_table"


def test_empty_docx_fails(upload_dir, work_dir, parser_state) -> None:
    path = upload_dir / "a.docx"
    Document().save(path)
    out = parse_docx(parser_state(upload_dir, work_dir, [path]))
    assert out["results"][0]["status"] == "failed"
    assert "未解析出内容" in out["results"][0]["error"]


def test_broken_docx_fails(upload_dir, work_dir, parser_state) -> None:
    path = upload_dir / "a.docx"
    path.write_bytes(b"not a docx")
    out = parse_docx(parser_state(upload_dir, work_dir, [path]))
    assert out["results"][0]["status"] == "failed"
