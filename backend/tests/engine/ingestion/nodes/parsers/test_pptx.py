"""PPTX parser：标题/正文/列表/表格/图片/备注/代码文本框。"""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches

from app.engine.ingestion.ir import load_ir
from app.engine.ingestion.nodes.parsers.pptx import parse_pptx

_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Y9Z0YwAAAAASUVORK5CYII="
)


def _make_pptx(path: Path) -> None:
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    slide.shapes.title.text = "第 1 页"
    body = slide.placeholders[1].text_frame
    body.text = "正文"
    bullet = body.add_paragraph()
    bullet.text = "要点"
    bullet.level = 1

    code = slide.shapes.add_textbox(Inches(0.5), Inches(3.0), Inches(4.0), Inches(1.0))
    code.text_frame.text = "print(1)"
    code.text_frame.paragraphs[0].runs[0].font.name = "Consolas"

    table = slide.shapes.add_table(2, 2, Inches(0.5), Inches(4.0), Inches(4.0), Inches(1.0)).table
    table.cell(0, 0).text = "a"
    table.cell(0, 1).text = "b"
    table.cell(1, 0).text = "1"
    table.cell(1, 1).text = "2"

    slide.shapes.add_picture(BytesIO(_PNG), Inches(5.0), Inches(0.5), Inches(1.0), Inches(1.0))
    slide.notes_slide.notes_text_frame.text = "演讲备注"
    presentation.save(path)


def test_pptx_extracts_structure(upload_dir, work_dir, parser_state) -> None:
    path = upload_dir / "a.pptx"
    _make_pptx(path)

    out = parse_pptx(parser_state(upload_dir, work_dir, [path]))

    assert out["results"][0]["status"] == "ok"
    document = load_ir(Path(out["ir_paths"][0]))
    blocks = document.blocks

    assert any(block.block_type == "title" and block.text == "第 1 页" for block in blocks)
    assert any(block.block_type == "paragraph" and block.text == "正文" for block in blocks)
    assert any(block.block_type == "list" and "要点" in block.text for block in blocks)
    assert any(block.block_type == "code" and block.text == "print(1)" for block in blocks)
    table = next(block for block in blocks if block.block_type == "table")
    assert table.meta["format"] == "markdown"
    assert "| a | b |" in table.text
    image = next(block for block in blocks if block.block_type == "image")
    assert image.asset_refs
    assert any(block.meta.get("slide_notes") for block in blocks)


def test_empty_pptx_fails(upload_dir, work_dir, parser_state) -> None:
    path = upload_dir / "a.pptx"
    Presentation().save(path)
    out = parse_pptx(parser_state(upload_dir, work_dir, [path]))
    assert out["results"][0]["status"] == "failed"
    assert "未解析出内容" in out["results"][0]["error"]


def test_broken_pptx_fails(upload_dir, work_dir, parser_state) -> None:
    path = upload_dir / "a.pptx"
    path.write_bytes(b"not a pptx")
    out = parse_pptx(parser_state(upload_dir, work_dir, [path]))
    assert out["results"][0]["status"] == "failed"
