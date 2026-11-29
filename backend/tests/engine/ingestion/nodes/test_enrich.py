"""enrich：确定性透传——校验 chunks.jsonl 契约、统计块类型并写 enrich_manifest。"""

from __future__ import annotations

import json
from pathlib import Path

from app.engine.ingestion.nodes import enrich as enrich_module


def _write_chunks(work_dir: Path, doc_id: str = "doc1", chunks: list[dict] | None = None) -> Path:
    path = work_dir / doc_id / "chunks.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if chunks is None:
        chunks = [
            {
                "chunk_id": f"ch_{index}",
                "doc_id": doc_id,
                "text": f"正文 {index}",
                "embed_text": f"Ch\n正文 {index}",
                "heading_path": ["Ch"],
                "block_type": "text",
                "metadata": {},
            }
            for index in range(2)
        ]
    path.write_text("\n".join(json.dumps(chunk, ensure_ascii=False) for chunk in chunks), encoding="utf-8")
    return path


def test_enrich_writes_manifest_and_passes_through(tmp_path: Path) -> None:
    chunks = [
        {
            "chunk_id": "ch_0",
            "doc_id": "doc1",
            "text": "正文",
            "embed_text": "Ch\n正文",
            "heading_path": ["Ch"],
            "block_type": "text",
            "metadata": {"images": [{"url": "images/a.png", "description": "图 A"}]},
        },
        {
            "chunk_id": "ch_1",
            "doc_id": "doc1",
            "text": "```py\nx = 1\n```",
            "embed_text": "Ch\ncode",
            "heading_path": ["Ch"],
            "block_type": "code",
            "metadata": {},
        },
    ]
    chunk_path = _write_chunks(tmp_path, chunks=chunks)

    out = enrich_module.enrich(
        {
            "chunk_paths": [str(chunk_path)],
            "results": [{"status": "ok"}],
            "chunk_results": [{"status": "ok"}],
        }
    )

    assert out["status"] == "ok"
    assert out["enriched_chunk_paths"] == [str(chunk_path)]
    assert out["enrich_results"][0]["status"] == "ok"
    assert out["enrich_results"][0]["chunk_count"] == 2
    assert out["enrich_results"][0]["image_count"] == 1
    manifest = json.loads((tmp_path / "doc1" / "enrich_manifest.json").read_text(encoding="utf-8"))
    assert manifest["enrichment"] == "passthrough"
    assert manifest["block_types"] == {"code": 1, "text": 1}
    # 透传：chunks.jsonl 原样保留，索引仍读同一份产物
    assert chunk_path.read_text(encoding="utf-8") == "\n".join(
        json.dumps(chunk, ensure_ascii=False) for chunk in chunks
    )


def test_enrich_rejects_missing_embed_text(tmp_path: Path) -> None:
    chunk_path = _write_chunks(
        tmp_path,
        chunks=[
            {"chunk_id": "ch_0", "doc_id": "doc1", "text": "正文", "heading_path": [], "block_type": "text"},
        ],
    )

    out = enrich_module.enrich(
        {
            "chunk_paths": [str(chunk_path)],
            "results": [{"status": "ok"}],
            "chunk_results": [{"status": "ok"}],
        }
    )

    # 上游解析/切分记为 ok、本阶段失败 → 整批 partial，文档单独 failed
    assert out["status"] == "partial"
    assert out["enrich_results"][0]["status"] == "failed"
    assert "embed_text" in out["enrich_results"][0]["error"]
    assert not (tmp_path / "doc1" / "enrich_manifest.json").exists()


def test_enrich_rejects_duplicate_chunk_ids(tmp_path: Path) -> None:
    chunk = {"chunk_id": "ch_0", "doc_id": "doc1", "text": "正文", "embed_text": "正文", "block_type": "text"}
    chunk_path = _write_chunks(tmp_path, chunks=[chunk, dict(chunk)])

    out = enrich_module.enrich(
        {
            "chunk_paths": [str(chunk_path)],
            "results": [{"status": "ok"}],
            "chunk_results": [{"status": "ok"}],
        }
    )

    assert out["status"] == "partial"
    assert "chunk_id 重复" in out["enrich_results"][0]["error"]


def test_enrich_isolates_bad_file(tmp_path: Path) -> None:
    good = _write_chunks(tmp_path, doc_id="good", chunks=[
        {"chunk_id": "ch_0", "doc_id": "good", "text": "正文", "embed_text": "正文", "block_type": "text"},
    ])
    bad = tmp_path / "bad" / "chunks.jsonl"
    bad.parent.mkdir(parents=True)
    bad.write_text("{broken", encoding="utf-8")

    out = enrich_module.enrich(
        {
            "chunk_paths": [str(good), str(bad)],
            "results": [{"status": "ok"}],
            "chunk_results": [{"status": "ok"}, {"status": "ok"}],
        }
    )

    assert out["status"] == "partial"
    assert [result["status"] for result in out["enrich_results"]] == ["ok", "failed"]


def test_enrich_empty_state_fails() -> None:
    out = enrich_module.enrich({})
    assert out["status"] == "failed"
    assert out["enrich_results"] == []
