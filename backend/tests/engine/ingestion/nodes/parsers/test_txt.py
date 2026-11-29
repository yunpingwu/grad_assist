"""TXT parser：按空行切段落，不做结构推断。"""

from __future__ import annotations

from pathlib import Path

from app.engine.ingestion.ir import load_ir
from app.engine.ingestion.nodes.parsers.txt import parse_txt


def test_txt_splits_paragraphs(upload_dir, work_dir, parser_state) -> None:
    path = upload_dir / "a.txt"
    path.write_text("第一段\n\n第二段\n仍属第二段\n", encoding="utf-8")

    out = parse_txt(parser_state(upload_dir, work_dir, [path]))

    assert out["results"][0]["status"] == "ok"
    document = load_ir(Path(out["ir_paths"][0]))
    assert [block.text for block in document.blocks] == ["第一段", "第二段\n仍属第二段"]
    assert document.title == "a"


def test_empty_txt_fails(upload_dir, work_dir, parser_state) -> None:
    path = upload_dir / "a.txt"
    path.write_text("  \n", encoding="utf-8")
    out = parse_txt(parser_state(upload_dir, work_dir, [path]))
    assert out["results"][0]["status"] == "failed"
    assert "为空" in out["results"][0]["error"]
