"""chunk 节点：heading/recursive、类型化块原子性与 chunk 文件。"""

from __future__ import annotations

import json
from pathlib import Path

from app.engine.ingestion.ir import DocumentBuilder, write_ir
from app.engine.ingestion.nodes import chunk as chunk_module
from app.engine.ingestion.nodes.chunk import ChunkConfig, chunk_document


class FakeCounter:
    name = "fake"

    def count(self, text: str) -> int:
        return len(text)


def _heading_document():
    builder = DocumentBuilder(doc_id="doc1", source_path="/upload/a.md", source_type="md", parser="md")
    builder.heading("Ch1", 1).paragraph("甲" * 300)
    builder.heading("1.1", 2).paragraph("乙" * 300)
    builder.heading("Ch2", 1).paragraph("丙" * 300)
    return builder.build()


def test_heading_strategy_uses_heading_path() -> None:
    chunks, manifest = chunk_document(
        _heading_document(),
        FakeCounter(),
        ChunkConfig(max_tokens=100, min_tokens=10),
    )

    assert manifest["strategy"] == "heading"
    assert chunks
    assert all(chunk["heading_path"] for chunk in chunks)
    assert any(chunk["heading_path"] == ["Ch1"] for chunk in chunks)
    assert any(chunk["heading_path"] == ["Ch1", "1.1"] for chunk in chunks)
    assert any(chunk["heading_path"] == ["Ch2"] for chunk in chunks)
    assert all(chunk["total_chunks"] == len(chunks) for chunk in chunks)
    assert any(chunk["embed_text"].startswith("Ch1 > 1.1\n") for chunk in chunks)


def test_two_headings_are_enough_for_heading_strategy() -> None:
    builder = DocumentBuilder(doc_id="doc1", source_path="/upload/a.html", source_type="html", parser="html")
    builder.heading("第一章", 1).paragraph("正文")
    builder.heading("1.1 小节", 2).paragraph("正文")
    document = builder.build()

    chunks, manifest = chunk_document(document, FakeCounter(), ChunkConfig(max_tokens=100, min_tokens=10))

    assert manifest["strategy"] == "heading"
    assert any(chunk["heading_path"] == ["第一章"] for chunk in chunks)
    assert any(chunk["heading_path"] == ["第一章", "1.1 小节"] for chunk in chunks)


def test_recursive_strategy_without_headings() -> None:
    builder = DocumentBuilder(doc_id="doc1", source_path="/upload/a.txt", source_type="txt", parser="text")
    builder.paragraph("甲" * 300)
    document = builder.build()

    chunks, manifest = chunk_document(document, FakeCounter(), ChunkConfig(max_tokens=100, min_tokens=10))

    assert manifest["strategy"] == "recursive"
    assert chunks
    assert all(chunk["heading_path"] == [] for chunk in chunks)


def test_code_and_table_are_atomic_images_and_equations_merge_into_text() -> None:
    builder = DocumentBuilder(doc_id="doc1", source_path="/upload/a.md", source_type="md", parser="md")
    builder.heading("Ch1", 1).paragraph("正文")
    builder.code("print(1)", "python")
    builder.table("| a | b |\n|---|---|\n| 1 | 2 |", caption="表 1")
    builder.image("images/a.png", "图 1")
    builder.equation("x^2")
    builder.heading("Ch2", 1).paragraph("正文")
    builder.heading("Ch3", 1).paragraph("正文")
    document = builder.build()

    chunks, _ = chunk_document(document, FakeCounter(), ChunkConfig(max_tokens=100, min_tokens=10))

    by_type = {chunk["block_type"]: chunk for chunk in chunks}
    assert "code" in by_type
    assert by_type["code"]["metadata"]["code"]["language"] == "python"
    assert "table" in by_type
    assert by_type["table"]["metadata"]["table"]["caption"] == "表 1"
    assert by_type["table"]["text"].startswith("【表: 表 1】\n")
    assert "【表: 表 1】" in by_type["table"]["embed_text"]
    assert "image" not in by_type and "equation" not in by_type
    merged = next(chunk for chunk in chunks if chunk["metadata"].get("images"))
    assert "【图: 图 1】" in merged["text"]
    assert "x^2" in merged["text"]
    assert merged["metadata"]["images"][0]["url"] == "images/a.png"


def test_table_without_caption_keeps_bare_marker() -> None:
    builder = DocumentBuilder(doc_id="doc1", source_path="/upload/a.md", source_type="md", parser="md")
    builder.heading("Ch1", 1).paragraph("正文")
    builder.table("| a |\n|---|\n| 1 |")
    builder.heading("Ch2", 1).paragraph("正文")
    document = builder.build()

    chunks, _ = chunk_document(document, FakeCounter(), ChunkConfig(max_tokens=100, min_tokens=10))

    table = next(chunk for chunk in chunks if chunk["block_type"] == "table")
    assert table["text"].startswith("【表】\n| a |")
    assert table["metadata"]["table"].get("caption") is None


def test_inline_images_become_markers_in_paragraph_text() -> None:
    builder = DocumentBuilder(doc_id="doc1", source_path="/upload/a.md", source_type="md", parser="md")
    asset = builder.asset("images/a.png", "图 1")
    builder.heading("Ch1", 1).paragraph("正文 ![](images/a.png)", asset_refs=[asset.asset_id])
    # DOCX 风格：图片只在 asset_refs，正文没有图片语法
    asset2 = builder.asset("assets/b.png", "图 2")
    builder.paragraph("第二段", asset_refs=[asset2.asset_id])
    document = builder.build()

    chunks, _ = chunk_document(document, FakeCounter(), ChunkConfig(max_tokens=1000, min_tokens=10))

    text = "\n".join(chunk["text"] for chunk in chunks)
    assert "【图: 图 1】" in text
    assert "【图: 图 2】" in text
    assert "![](" not in text
    assert sum(len(chunk["metadata"].get("images") or []) for chunk in chunks) == 2


def test_small_sibling_text_is_merged_under_parent() -> None:
    builder = DocumentBuilder(doc_id="doc1", source_path="/upload/a.md", source_type="md", parser="md")
    builder.heading("Ch1", 1)
    builder.heading("A", 2).paragraph("甲" * 20)
    builder.heading("B", 2).paragraph("乙" * 20)
    builder.heading("Ch2", 1).paragraph("丙" * 20)
    document = builder.build()

    chunks, _ = chunk_document(
        document,
        FakeCounter(),
        ChunkConfig(max_tokens=100, min_tokens=50),
    )

    merged = [chunk for chunk in chunks if chunk["metadata"].get("merged_sections")]
    assert len(merged) == 1
    assert merged[0]["heading_path"] == ["Ch1"]
    assert merged[0]["metadata"]["merged_sections"] == ["A", "B"]


def test_heading_depth_keeps_deeper_titles_in_body() -> None:
    builder = DocumentBuilder(doc_id="doc1", source_path="/upload/a.pdf", source_type="pdf", parser="mineru")
    builder.heading("Ch1", 1).paragraph("a")
    builder.heading("Sec", 2).paragraph("b")
    builder.heading("Sub", 3).paragraph("c")
    builder.heading("Ch2", 1).paragraph("d")
    document = builder.build()

    chunks, _ = chunk_document(document, FakeCounter(), ChunkConfig(max_tokens=100, min_tokens=10, heading_depth=2))

    assert all(len(chunk["heading_path"]) <= 2 for chunk in chunks)
    assert any("Sub" in chunk["text"] for chunk in chunks)
    assert any(chunk["heading_path"] == ["Ch1", "Sec"] for chunk in chunks)


def test_chunk_ids_are_deterministic() -> None:
    document = _heading_document()
    first, _ = chunk_document(document, FakeCounter(), ChunkConfig(max_tokens=100, min_tokens=10))
    second, _ = chunk_document(document, FakeCounter(), ChunkConfig(max_tokens=100, min_tokens=10))
    assert [chunk["chunk_id"] for chunk in first] == [chunk["chunk_id"] for chunk in second]


def test_chunk_node_writes_files(tmp_path, monkeypatch) -> None:
    work_dir = tmp_path / "work"
    document = _heading_document()
    ir_path = work_dir / document.doc_id / "ir.json"
    write_ir(document, ir_path)
    monkeypatch.setattr(chunk_module, "get_token_counter", lambda: FakeCounter())

    out = chunk_module.chunk({"ir_paths": [str(ir_path)], "work_dir": str(work_dir), "results": []})

    assert out["status"] == "ok"
    assert out["chunk_results"][0]["status"] == "ok"
    chunk_path = Path(out["chunk_paths"][0])
    assert chunk_path.is_file()
    lines = [json.loads(line) for line in chunk_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == out["chunk_results"][0]["chunk_count"]
    assert (work_dir / document.doc_id / "chunk_manifest.json").is_file()


def test_chunk_node_isolates_bad_ir(tmp_path, monkeypatch) -> None:
    work_dir = tmp_path / "work"
    bad = work_dir / "doc1" / "ir.json"
    bad.parent.mkdir(parents=True)
    bad.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(chunk_module, "get_token_counter", lambda: FakeCounter())

    out = chunk_module.chunk({"ir_paths": [str(bad)], "work_dir": str(work_dir), "results": []})

    assert out["status"] == "failed"
    assert out["chunk_results"][0]["status"] == "failed"
