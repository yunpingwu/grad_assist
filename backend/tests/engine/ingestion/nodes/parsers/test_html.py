"""HTML parser：trafilatura 去噪 + lxml XPath 结构映射。"""

from __future__ import annotations

from pathlib import Path

from app.engine.ingestion.ir import load_ir
from app.engine.ingestion.nodes.parsers.html import parse_html

_FIXTURE = Path(__file__).resolve().parents[3] / "ingestion" / "fixtures" / "sample.html"


def test_html_extracts_structure(upload_dir, work_dir, parser_state) -> None:
    path = upload_dir / "a.html"
    path.write_text(_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")

    out = parse_html(parser_state(upload_dir, work_dir, [path]))

    assert out["results"][0]["status"] == "ok"
    document = load_ir(Path(out["ir_paths"][0]))
    blocks = document.blocks

    headings = [block.text for block in blocks if block.block_type == "title"]
    assert "第一章" in headings
    assert "1.1 代码" in headings

    code = next(block for block in blocks if block.block_type == "code")
    assert code.meta["language"] == "python"
    assert "print(1)" in code.text

    tables = [block for block in blocks if block.block_type == "table"]
    assert len(tables) == 2
    assert tables[0].meta["format"] == "markdown"
    assert "| a | b |" in tables[0].text
    assert tables[0].meta["caption"] == "表 1"
    assert tables[1].meta["format"] == "html"
    assert "colspan" in tables[1].meta["raw_html"]

    image_blocks = [block for block in blocks if block.block_type == "image"]
    assert image_blocks
    assert document.assets
    assert any(asset.uri == "images/fig.png" for asset in document.assets.values())
    assert any(asset.caption == "图 1 说明" for asset in document.assets.values())

    all_text = " ".join(block.text for block in blocks)
    assert "导航不要" not in all_text
    assert "页脚不要" not in all_text


def test_empty_html_fails(upload_dir, work_dir, parser_state) -> None:
    path = upload_dir / "a.html"
    path.write_text("   ", encoding="utf-8")
    out = parse_html(parser_state(upload_dir, work_dir, [path]))
    assert out["results"][0]["status"] == "failed"
