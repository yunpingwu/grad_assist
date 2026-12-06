"""eval/rag 检索接缝测试：钉住「按题集 collection 检索」与配置分支，不碰真实 Milvus/LLM。"""

import asyncio

import pytest

from eval.rag import rag


def _fake_embeddings():
    async def _embed(texts: list[str]) -> dict:
        return {
            "dense": [[0.1, 0.2] for _ in texts],
            "sparse": [{0: 1.0} for _ in texts],
        }

    return _embed


def test_retrieve_hyb50_uses_collection_and_weights(monkeypatch) -> None:
    """hyb_50：检索目标取调用方传入的 collection，权重与输出字段按数据集口径。"""
    seen: dict = {}

    def _fake_hybrid(dense_vector, sparse_vector, collection_name, **kwargs) -> list[dict]:
        seen.update(collection=collection_name, **kwargs)
        return [{"id": "c1", "entity": {"text": "片段", "chapter": "第1章"}}]

    monkeypatch.setattr(rag, "agenerate_embeddings", _fake_embeddings())
    monkeypatch.setattr(rag, "hybrid_search", _fake_hybrid)

    hits = asyncio.run(rag.retrieve("什么是数组？", "tb_test", "hyb_50"))

    assert [hit.id for hit in hits] == ["c1"]
    assert seen["collection"] == "tb_test", "检索未使用题集里的 collection"
    assert seen["weights"] == rag.HYB50_WEIGHTS
    assert seen["output_fields"] == rag._OUTPUT_FIELDS


def test_retrieve_deep_uses_collection_for_both_channels(monkeypatch) -> None:
    """rerank：两路召回都落在同一个 collection，融合后交精排。"""
    collections: list[str] = []

    async def _fake_hyde(question: str) -> str:
        return "假设文档"

    async def _fake_vectors(collection: str, dense, sparse, limit: int, **kwargs) -> list[dict]:
        collections.append(collection)
        return [{"id": f"c{len(collections)}", "entity": {"text": "片段", "chapter": "第1章"}}]

    async def _fake_rrf(embedding_chunks, hyde_chunks) -> list[dict]:
        return [{"rrf_score": 1.0, "hit": embedding_chunks[0]}, {"rrf_score": 0.5, "hit": hyde_chunks[0]}]

    async def _fake_rerank(question, merged, top_k, alpha) -> list[dict]:
        return [merged[0]["hit"]]

    monkeypatch.setattr(rag, "hyde_doc_generate", _fake_hyde)
    monkeypatch.setattr(rag, "agenerate_embeddings", _fake_embeddings())
    monkeypatch.setattr(rag, "search_by_vectors_in_collection", _fake_vectors)
    monkeypatch.setattr(rag, "rrf_merge", _fake_rrf)
    monkeypatch.setattr(rag, "arerank_chunks_weighted", _fake_rerank)

    hits = asyncio.run(rag.retrieve("什么是数组？", "tb_test", "rerank"))

    assert [hit.id for hit in hits] == ["c1"]
    assert collections == ["tb_test", "tb_test"], f"两路召回 collection 不一致: {collections}"


def test_retrieve_rejects_bad_config_or_missing_collection() -> None:
    with pytest.raises(ValueError, match="未知配置"):
        asyncio.run(rag.retrieve("问题", "tb_test", "unknown"))
    with pytest.raises(ValueError, match="缺少 collection"):
        asyncio.run(rag.retrieve("问题", "", "hyb_50"))
