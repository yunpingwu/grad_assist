"""rerank 精排测试：桩掉异步打分器，验证加权融合、排序、截断与空输入守卫。"""

import asyncio

import pytest

from app.engine.assistant.search import rerank


def _hit(doc_id: str, text: str) -> dict:
    return {"id": doc_id, "distance": 0.5, "entity": {"text": text}}


def _merged() -> list[dict]:
    """rrf_merge 的产物形态：rrf_score 高的是 doc_a。"""
    return [
        {"rrf_score": 1.0, "hit": _hit("doc_a", "指针是C语言核心概念。")},
        {"rrf_score": 0.5, "hit": _hit("doc_b", "数组是相同类型元素集合。")},
    ]


def test_weighted_ranks_by_rerank_when_alpha_one(monkeypatch) -> None:
    """alpha=1.0：完全按精排分排序，分数与 RRF 分都挂在结果上。"""

    async def _fake_scores(query: str, texts: list[str]) -> list[float]:
        return [0.1, 0.9]

    monkeypatch.setattr(rerank, "arerank_scores", _fake_scores)
    top = asyncio.run(rerank.arerank_chunks_weighted("什么是指针？", _merged(), top_k=2, alpha=1.0))

    assert [h["id"] for h in top] == ["doc_b", "doc_a"], f"未按精排分降序: {top}"
    assert top[0]["rerank_score"] == 0.9 and top[0]["rrf_score"] == 0.5, "精排分/RRF 分未挂载"


def test_weighted_falls_back_to_rrf_when_alpha_zero(monkeypatch) -> None:
    """alpha=0：精排分与 RRF 序相反时，结果应回到 RRF 顺序。"""

    async def _fake_scores(query: str, texts: list[str]) -> list[float]:
        return [0.1, 0.9]

    monkeypatch.setattr(rerank, "arerank_scores", _fake_scores)
    top = asyncio.run(rerank.arerank_chunks_weighted("什么是指针？", _merged(), top_k=2, alpha=0.0))

    assert [h["id"] for h in top] == ["doc_a", "doc_b"], f"alpha=0 未退化为 RRF 序: {top}"


def test_weighted_truncates_top_k(monkeypatch) -> None:
    async def _fake_scores(query: str, texts: list[str]) -> list[float]:
        return [0.2, 0.8]

    monkeypatch.setattr(rerank, "arerank_scores", _fake_scores)
    top = asyncio.run(rerank.arerank_chunks_weighted("什么是指针？", _merged(), top_k=1, alpha=1.0))

    assert len(top) == 1 and top[0]["id"] == "doc_b", f"应只保留 TOP1: {top}"


def test_weighted_rejects_empty(monkeypatch) -> None:
    async def _fake_scores(query: str, texts: list[str]) -> list[float]:
        return []

    monkeypatch.setattr(rerank, "arerank_scores", _fake_scores)
    with pytest.raises(ValueError, match="无候选片段可精排"):
        asyncio.run(rerank.arerank_chunks_weighted("什么是指针？", [], top_k=2, alpha=0.5))
    with pytest.raises(ValueError, match="精排查询为空"):
        asyncio.run(rerank.arerank_chunks_weighted("", _merged(), top_k=2, alpha=0.5))
