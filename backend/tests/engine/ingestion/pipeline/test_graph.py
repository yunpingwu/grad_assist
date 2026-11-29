"""通用摄入图：目录输入 + Send 并行解析 + finalize 汇聚。"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from app.engine.ingestion.ir import load_ir
from app.engine.ingestion.pipeline.graph import build_ingestion_graph


def _invoke(upload_dir: Path, work_dir: Path) -> dict:
    graph = build_ingestion_graph(stop_after="finalize")
    return asyncio.run(graph.ainvoke({"upload_dir": str(upload_dir), "work_dir": str(work_dir)}))


def test_single_markdown(upload_dir, work_dir) -> None:
    path = upload_dir / "a.md"
    path.write_text("# A\n\n正文\n", encoding="utf-8")

    out = _invoke(upload_dir, work_dir)

    assert out["status"] == "ok"
    assert len(out["ir_paths"]) == 1
    document = load_ir(Path(out["ir_paths"][0]))
    assert document.title == "A"
    assert document.blocks[0].block_type == "title"


def test_mixed_markdown_and_text_are_merged(upload_dir, work_dir) -> None:
    (upload_dir / "a.md").write_text("# A\n\n正文\n", encoding="utf-8")
    (upload_dir / "b.txt").write_text("纯文本\n", encoding="utf-8")

    out = _invoke(upload_dir, work_dir)

    assert out["status"] == "ok"
    assert len(out["ir_paths"]) == 2
    assert {result["status"] for result in out["results"]} == {"ok"}
    assert all(Path(path).exists() for path in out["ir_paths"])


def test_unknown_format_fails_but_graph_completes(upload_dir, work_dir) -> None:
    (upload_dir / "a.bin").write_bytes(b"\x00\x01")

    out = _invoke(upload_dir, work_dir)

    assert out["status"] == "failed"
    assert ".bin" in out["results"][0]["error"]


def test_pdf_failure_is_isolated(upload_dir, work_dir, monkeypatch) -> None:
    from app.engine.ingestion.ir import IngestionError
    from app.engine.ingestion.nodes.parsers import pdf as pdf_module

    async def fail(*args, **kwargs):
        raise IngestionError("mock mineru failure")

    monkeypatch.setattr(pdf_module, "_mineru_parse", fail)
    (upload_dir / "a.pdf").write_bytes(b"%PDF-1.7\n")

    out = _invoke(upload_dir, work_dir)

    assert out["status"] == "failed"
    assert "PDF 解析失败" in out["results"][0]["error"]


def test_empty_upload_dir_fails_without_crashing(upload_dir, work_dir) -> None:
    out = _invoke(upload_dir, work_dir)
    assert out["status"] == "failed"
    assert out["results"][0]["error"] == "上传目录没有文件"


def test_missing_upload_dir_fails(upload_dir, work_dir) -> None:
    out = _invoke(upload_dir / "missing", work_dir)
    assert out["status"] == "failed"
    assert "不存在" in out["results"][0]["error"]


def test_unknown_stop_after_raises() -> None:
    with pytest.raises(ValueError, match="未知的 stop_after"):
        build_ingestion_graph(stop_after="nope")


def test_full_graph_contains_later_stages() -> None:
    graph = build_ingestion_graph()
    nodes = graph.get_graph().nodes
    for name in ("prepare", "finalize", "chunk", "enrich", "index"):
        assert name in nodes


def test_chunk_stage(upload_dir, work_dir, monkeypatch) -> None:
    from app.engine.ingestion.nodes import chunk as chunk_module

    class FakeCounter:
        name = "fake"

        def count(self, text: str) -> int:
            return len(text)

    monkeypatch.setattr(chunk_module, "get_token_counter", lambda: FakeCounter())
    (upload_dir / "a.md").write_text("# A\n\n" + "正文" * 200, encoding="utf-8")
    (upload_dir / "b.txt").write_text("纯文本\n", encoding="utf-8")

    graph = build_ingestion_graph(stop_after="chunk")
    out = asyncio.run(graph.ainvoke({"upload_dir": str(upload_dir), "work_dir": str(work_dir)}))

    assert out["status"] == "ok"
    assert len(out["chunk_paths"]) == 2
    assert all(Path(path).is_file() for path in out["chunk_paths"])
    assert all(result["status"] == "ok" for result in out["chunk_results"])


def test_full_pipeline_runs_through_index(upload_dir, work_dir, monkeypatch) -> None:
    from app.engine.ingestion.nodes import chunk as chunk_module
    from app.engine.ingestion.nodes import index as index_module

    class FakeCounter:
        name = "fake"

        def count(self, text: str) -> int:
            return len(text)

    monkeypatch.setattr(chunk_module, "get_token_counter", lambda: FakeCounter())

    async def fake_embeddings(texts):
        return {"dense": [[0.1, 0.2] for _ in texts], "sparse": [{1: 0.5} for _ in texts]}

    calls: dict[str, object] = {}
    monkeypatch.setattr(index_module, "agenerate_embeddings", fake_embeddings)
    monkeypatch.setattr(
        index_module.knowledge_store, "ensure_knowledge_collection", lambda name: calls.update(knowledge=name)
    )
    monkeypatch.setattr(index_module.milvus_client, "delete_by_expr", lambda name, expr: None)
    monkeypatch.setattr(index_module.milvus_client, "batch_insert", lambda name, rows, flush=True: len(rows))
    monkeypatch.setattr(index_module.milvus_client, "flush_collection", lambda name: None)

    (upload_dir / "a.md").write_text("# A\n\n" + "正文" * 200, encoding="utf-8")
    (upload_dir / "b.txt").write_text("纯文本\n", encoding="utf-8")

    from app.engine.core.knowledge import knowledge_collection_name_for_kb

    graph = build_ingestion_graph(stop_after="index")
    out = asyncio.run(
        graph.ainvoke(
            {"upload_dir": str(upload_dir), "work_dir": str(work_dir), "kb_id": "kb_test"}
        )
    )

    assert out["status"] == "ok"
    assert {result["status"] for result in out["index_results"]} == {"ok"}
    assert calls["knowledge"] == knowledge_collection_name_for_kb("kb_test")
    # enrich 在 index 之前跑过，每份文档都有增强清单
    assert all((Path(path).parent / "enrich_manifest.json").is_file() for path in out["chunk_paths"])
