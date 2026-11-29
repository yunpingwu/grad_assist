"""DocumentBuilder / ParsedDocument：ID、标题树、校验与 JSON 往返。"""

from __future__ import annotations

import pytest

from app.engine.ingestion.ir import (
    Block,
    DocumentBuilder,
    ParsedDocument,
    ParseError,
    doc_id_for,
)


def _builder() -> DocumentBuilder:
    return DocumentBuilder(doc_id="doc1", source_path="/upload/a.md", source_type="md", parser="markdown")


def test_builder_assigns_ids_tree_and_parents() -> None:
    builder = _builder()
    builder.heading("A", 1).paragraph("p1").heading("B", 2).paragraph("p2").heading("C", 3).heading("D", 2)
    document = builder.build()

    a, p1, b, p2, c, d = document.blocks
    assert document.title == "A"
    assert a.parent_id is None
    assert p1.parent_id == a.block_id
    assert b.parent_id == a.block_id
    assert p2.parent_id == b.block_id
    assert c.parent_id == b.block_id
    assert d.parent_id == a.block_id
    assert [child.title for child in document.heading_tree.children] == ["A"]
    assert [child.title for child in document.heading_tree.children[0].children] == ["B", "D"]


def test_builder_handles_skipped_heading_levels_and_multiple_h1() -> None:
    builder = _builder()
    builder.heading("A", 1).heading("C", 3).heading("B", 1)
    document = builder.build()
    a, c, b = document.blocks
    assert c.parent_id == a.block_id
    assert b.parent_id is None
    assert [child.title for child in document.heading_tree.children] == ["A", "B"]


def test_builder_ids_are_deterministic() -> None:
    first = _builder()
    first.heading("A", 1).paragraph("p")
    second = _builder()
    second.heading("A", 1).paragraph("p")
    assert [block.block_id for block in first.build().blocks] == [block.block_id for block in second.build().blocks]


def test_builder_extracts_code_table_and_image() -> None:
    builder = _builder()
    builder.code("print(1)", "python")
    builder.table("| a | b |\n|---|---|\n| 1 | 2 |", caption="表 1", meta={"n_rows": 2, "n_cols": 2})
    builder.image("images/a.png", "图 1")
    document = builder.build()

    code, table, image = document.blocks
    assert code.meta["language"] == "python"
    assert table.meta["format"] == "markdown"
    assert table.meta["caption"] == "表 1"
    assert image.asset_refs
    assert image.asset_refs[0] in document.assets


def test_document_json_roundtrip() -> None:
    builder = _builder()
    builder.heading("A", 1).paragraph("正文").image("images/a.png", "图")
    document = builder.build()
    assert ParsedDocument.from_dict(document.to_dict()) == document


def test_invalid_title_level_raises() -> None:
    builder = _builder()
    builder.heading("A", 7)
    with pytest.raises(ParseError, match="level"):
        builder.build()


def test_empty_table_raises() -> None:
    builder = _builder()
    builder.table("")
    with pytest.raises(ParseError, match="表格为空"):
        builder.build()


def test_image_block_without_asset_raises() -> None:
    builder = _builder()
    builder.blocks.append(Block(block_type="image", text="图"))
    with pytest.raises(ParseError, match="asset_refs"):
        builder.build()


def test_doc_id_is_relative_to_upload_dir(tmp_path) -> None:
    upload = tmp_path / "upload"
    nested = upload / "sub"
    nested.mkdir(parents=True)
    path = nested / "a.md"
    path.write_text("x", encoding="utf-8")

    assert doc_id_for(path, upload) == doc_id_for(path, upload)
    assert doc_id_for(path, upload) != doc_id_for(path, None)
    assert len(doc_id_for(path, upload)) == 16
    # 同一文件灌进不同 KB 必须是不同 document，否则 PG 主键会串库
    assert doc_id_for(path, upload, "kb_a") != doc_id_for(path, upload, "kb_b")
