"""PDF parser：content_list 映射 + MinerU 失败隔离。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from app.engine.ingestion.ir import Block, DocumentBuilder, IngestionError, load_ir
from app.engine.ingestion.nodes.parsers import pdf as pdf_module
from app.engine.ingestion.nodes.parsers.pdf import (
    _extract_content_list,
    _normalize_heading_levels,
    parse_pdf,
)
from app.engine.ingestion.utils.mineru import MineruError

_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010804000000b51c0c020000000b4944415478da63f8ff1f0003eb01f58f59d18c0000000049454e44ae426082"
)


def _artifact(tmp_path: Path) -> Path:
    artifact = tmp_path / "artifact"
    (artifact / "images").mkdir(parents=True)
    (artifact / "images" / "a.png").write_bytes(_PNG)
    data = [
        {"type": "text", "text": "第 1 章", "text_level": "1", "page_idx": "0", "bbox": [0, 0, 100, 20]},
        {"type": "text", "text": "正文", "page_idx": "0", "bbox": [0, 20, 100, 40]},
        {"type": "header", "text": "页眉不要", "page_idx": "0"},
        {"type": "footer", "text": "页脚不要", "page_idx": "0"},
        {"type": "page_number", "text": "1", "page_idx": "0"},
        {"type": "ref_text", "text": "[1] 参考文献不要", "page_idx": "0"},
        {
            "type": "table",
            "table_body": "<table><tr><th>a</th><th>b</th></tr><tr><td>1</td><td>2</td></tr></table>",
            "table_caption": "['表 1']",
            "page_idx": "0",
        },
        {
            "type": "table",
            "table_body": "<table><tr><td colspan='2'>合并</td></tr><tr><td>1</td><td>2</td></tr></table>",
            "page_idx": "0",
        },
        {"type": "image", "img_path": "images/a.png", "image_caption": "['图 1']", "page_idx": "0"},
        {"type": "chart", "img_path": "images/a.png", "chart_caption": "['图 2']", "page_idx": "0"},
        {"type": "equation", "text": "$$\nx^2\n$$", "page_idx": "0"},
        {"type": "code", "code_body": "```txt\nSELECT 1\n```", "page_idx": "0"},
        {"type": "page_footnote", "text": "脚注内容", "page_idx": "0"},
    ]
    (artifact / "uuid_content_list.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return artifact


def test_content_list_mapping(tmp_path) -> None:
    artifact = _artifact(tmp_path)
    builder = DocumentBuilder(doc_id="doc1", source_path="/upload/a.pdf", source_type="pdf", parser="mineru")
    _extract_content_list(
        builder,
        json.loads((artifact / "uuid_content_list.json").read_text(encoding="utf-8")),
        artifact,
        tmp_path / "doc1" / "assets",
    )
    document = builder.build()

    assert [block.block_type for block in document.blocks] == [
        "title",
        "paragraph",
        "table",
        "table",
        "image",
        "image",
        "equation",
        "code",
        "paragraph",
    ]
    assert document.blocks[0].level == 1
    assert document.blocks[0].page_idx == 0
    assert document.blocks[0].bbox == (0.0, 0.0, 100.0, 20.0)
    assert document.blocks[2].meta["format"] == "markdown"
    assert document.blocks[2].meta["caption"] == "表 1"
    assert document.blocks[3].meta["format"] == "html"
    assert "colspan" in document.blocks[3].meta["raw_html"]
    image = document.blocks[4]
    assert image.asset_refs
    asset = document.assets[image.asset_refs[0]]
    assert asset.uri.startswith("assets/")
    assert (tmp_path / "doc1" / asset.uri).is_file()
    assert image.text == "图 1"
    assert document.blocks[5].text == "图 2"
    assert document.blocks[6].text == "x^2"
    assert document.blocks[7].text == "SELECT 1"
    assert document.blocks[7].meta["language"] == "txt"
    assert document.blocks[8].text == "脚注内容"
    assert document.blocks[8].meta["source"] == "page_footnote"
    all_text = " ".join(block.text for block in document.blocks)
    assert "页眉不要" not in all_text
    assert "页脚不要" not in all_text
    assert "参考文献不要" not in all_text


def test_parse_pdf_uses_mineru_artifact(tmp_path, upload_dir, work_dir, parser_state, monkeypatch) -> None:
    artifact = _artifact(tmp_path)
    path = upload_dir / "a.pdf"
    path.write_bytes(b"%PDF-1.7\n")

    async def fake_mineru(*args, **kwargs):
        return artifact

    monkeypatch.setattr(pdf_module, "_pdf_info", lambda path: (1, 1024))
    monkeypatch.setattr(pdf_module, "_mineru_parse", fake_mineru)
    out = asyncio.run(parse_pdf(parser_state(upload_dir, work_dir, [path])))

    assert out["results"][0]["status"] == "ok"
    document = load_ir(Path(out["ir_paths"][0]))
    assert document.source_type == "pdf"
    assert document.parser == "mineru"
    assert document.meta["mineru_parts"] == [str(artifact)]


def test_parse_pdf_mineru_failure_is_isolated(tmp_path, upload_dir, work_dir, parser_state, monkeypatch) -> None:
    path = upload_dir / "a.pdf"
    path.write_bytes(b"%PDF-1.7\n")

    async def fail(*args, **kwargs):
        raise MineruError("mock failure")

    monkeypatch.setattr(pdf_module, "_pdf_info", lambda path: (1, 1024))
    monkeypatch.setattr(pdf_module, "_mineru_parse", fail)
    out = asyncio.run(parse_pdf(parser_state(upload_dir, work_dir, [path])))

    assert out["results"][0]["status"] == "failed"
    assert "mock failure" in out["results"][0]["error"]


def test_missing_content_list_fails(tmp_path, upload_dir, work_dir, parser_state, monkeypatch) -> None:
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    path = upload_dir / "a.pdf"
    path.write_bytes(b"%PDF-1.7\n")

    async def fake_mineru(*args, **kwargs):
        return artifact

    monkeypatch.setattr(pdf_module, "_pdf_info", lambda path: (1, 1024))
    monkeypatch.setattr(pdf_module, "_mineru_parse", fake_mineru)
    out = asyncio.run(parse_pdf(parser_state(upload_dir, work_dir, [path])))

    assert out["results"][0]["status"] == "failed"
    assert "content_list.json" in out["results"][0]["error"]


@pytest.mark.parametrize(
    ("pages", "size", "expected"),
    [
        (199, 199_999_999, False),
        (200, 200_000_000, False),  # 边界按包含处理
        (201, 200_000_000, True),
        (200, 200_000_001, True),
        (201, 200_000_001, True),
        (1, 200_000_001, True),
    ],
)
def test_needs_split_boundaries(pages, size, expected) -> None:
    assert pdf_module._needs_split(pages, size) is expected


def test_normalize_pdf_heading_levels() -> None:
    blocks = [
        Block(block_type="title", text="第 1 章", level=2),
        Block(block_type="title", text="1.1 概述", level=2),
        Block(block_type="title", text="1.1.1 概念", level=2),
        Block(block_type="title", text="1. 前言列表项", level=2),
        Block(block_type="title", text="(1) 子项", level=2),
        Block(block_type="title", text="一、小结", level=2),
        Block(block_type="title", text="参考文献", level=2),
        Block(block_type="title", text="普通标题", level=2),
    ]
    _normalize_heading_levels(blocks)
    assert [block.level for block in blocks] == [1, 2, 3, 4, 4, 2, 1, 2]


def test_zero_page_pdf_fails(upload_dir, work_dir, parser_state, monkeypatch) -> None:
    path = upload_dir / "a.pdf"
    path.write_bytes(b"%PDF-1.7\n")
    monkeypatch.setattr(pdf_module, "_pdf_info", lambda path: (0, 0))

    out = asyncio.run(parse_pdf(parser_state(upload_dir, work_dir, [path])))

    assert out["results"][0]["status"] == "failed"
    assert "没有页面" in out["results"][0]["error"]


def _blank_pdf(path: Path, pages: int) -> None:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    with path.open("wb") as fh:
        writer.write(fh)


def test_split_pdf_by_pages(tmp_path) -> None:
    path = tmp_path / "big.pdf"
    _blank_pdf(path, 5)

    parts = pdf_module._split_pdf(path, tmp_path / "split", max_pages=2, max_bytes=10**9)

    assert [(start, end) for _, start, end in parts] == [(0, 2), (2, 4), (4, 5)]
    assert [len(PdfReader(str(part)).pages) for part, _, _ in parts] == [2, 2, 1]


def test_split_pdf_rejects_oversized_single_page(tmp_path) -> None:
    path = tmp_path / "one.pdf"
    _blank_pdf(path, 1)

    with pytest.raises(IngestionError, match="单页超过"):
        pdf_module._split_pdf(path, tmp_path / "split", max_pages=1, max_bytes=0)


def test_parse_pdf_splits_and_merges_by_page_offset(
    tmp_path, upload_dir, work_dir, parser_state, monkeypatch
) -> None:
    artifact1 = tmp_path / "artifact1"
    artifact1.mkdir()
    (artifact1 / "content_list.json").write_text(
        json.dumps([{"type": "text", "text": "A", "page_idx": 0}, {"type": "text", "text": "B", "page_idx": 1}]),
        encoding="utf-8",
    )
    artifact2 = tmp_path / "artifact2"
    artifact2.mkdir()
    (artifact2 / "content_list.json").write_text(
        json.dumps([{"type": "text", "text": "C", "page_idx": 0}, {"type": "text", "text": "D", "page_idx": 1}]),
        encoding="utf-8",
    )

    part1 = tmp_path / "part_0000.pdf"
    part1.write_bytes(b"x")
    part2 = tmp_path / "part_0001.pdf"
    part2.write_bytes(b"x")

    monkeypatch.setattr(pdf_module, "_pdf_info", lambda path: (5, pdf_module.MINERU_MAX_BYTES + 1))
    monkeypatch.setattr(pdf_module, "_split_pdf", lambda *args, **kwargs: [(part1, 0, 3), (part2, 3, 5)])

    async def fake_parts(parts, output_dir):
        return [artifact1, artifact2]

    monkeypatch.setattr(pdf_module, "_mineru_parse_parts", fake_parts)
    path = upload_dir / "a.pdf"
    path.write_bytes(b"%PDF-1.7\n")

    out = asyncio.run(parse_pdf(parser_state(upload_dir, work_dir, [path])))

    assert out["results"][0]["status"] == "ok"
    document = load_ir(Path(out["ir_paths"][0]))
    assert [block.page_idx for block in document.blocks] == [0, 1, 3, 4]
    assert len(document.meta["split_parts"]) == 2
    assert document.meta["mineru_parts"] == [str(artifact1), str(artifact2)]
