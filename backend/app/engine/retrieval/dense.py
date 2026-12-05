"""向量混合检索：collection 级函数 + 旧教材名包装。

Agent 走 KB 时由 Web 层解析出 ``collection_name``，直接调 ``*_in_collection``；
离线评测仍按教材名走 ``get_collection_by_name`` 的旧包装。
"""

from __future__ import annotations

from app.engine.core import logger
from app.engine.ml.embedding import agenerate_embeddings
from app.engine.retrieval.store import escape_expr_value, get_collection_by_name, hybrid_search
from app.engine.trace import stage


def _chapter_expr(chapter: str | None) -> str | None:
    """旧教材 collection 的章节过滤表达式（chapter 字段）。"""
    if not chapter:
        return None
    return f'chapter == "{escape_expr_value(chapter)}"'


def heading_path_expr(chapter: str | None) -> str | None:
    """KB collection 的章节过滤：heading_path 前缀匹配（如「第3章」）。"""
    if not chapter:
        return None
    return f'heading_path like "{escape_expr_value(chapter)}%"'


async def search_by_vectors_in_collection(
    collection_name: str,
    dense_vec: list[float],
    sparse_vec: dict[int, float],
    chapter: str | None = None,
    limit: int = 5,
    *,
    expr: str | None = None,
    output_fields: list[str] | None = None,
) -> list[dict]:
    """用已算好的 dense/sparse 向量在指定 collection 做混合检索。

    ``expr`` 优先于旧的 ``chapter`` 字段过滤；KB 传 heading_path 前缀表达式，
    并通过 ``output_fields`` 指定 KB 实际存在的字段。
    """
    with stage("milvus_search_ms"):
        return hybrid_search(
            dense_vec,
            sparse_vec,
            collection_name,
            expr=expr if expr is not None else _chapter_expr(chapter),
            limit=limit,
            output_fields=output_fields,
        )


async def search_by_query_in_collection(
    collection_name: str,
    search_query: str,
    chapter: str | None = None,
    limit: int = 5,
    *,
    expr: str | None = None,
    output_fields: list[str] | None = None,
) -> list[dict]:
    """先编码检索问句，再在指定 collection 做混合搜索（可选章节过滤）。"""
    if not search_query:
        raise ValueError("检索问句为空")
    # 生成问题向量（异步派发到线程池，避免阻塞事件循环）
    query_embedding = await agenerate_embeddings([search_query])
    logger.info(f"提问向量生成结果: {query_embedding}")
    return await search_by_vectors_in_collection(
        collection_name,
        query_embedding.get("dense")[0],
        query_embedding.get("sparse")[0],
        chapter,
        limit,
        expr=expr,
        output_fields=output_fields,
    )


async def search_by_vectors(
    textbook_name: str,
    dense_vec: list[float],
    sparse_vec: dict[int, float],
    chapter: str | None = None,
    limit: int = 5,
) -> list[dict]:
    """旧教材名入口：按注册表解析 collection 后检索（离线评测使用）。"""
    collection_name = get_collection_by_name(textbook_name)
    if not collection_name:
        raise ValueError(f"教材未登记: {textbook_name}")
    return await search_by_vectors_in_collection(
        collection_name, dense_vec, sparse_vec, chapter, limit
    )


async def search_by_query(
    textbook_name: str,
    search_query: str,
    chapter: str | None = None,
    limit: int = 5,
) -> list[dict]:
    """旧教材名入口：按注册表解析 collection 后检索（离线评测使用）。"""
    if not search_query:
        raise ValueError("检索问句为空")
    collection_name = get_collection_by_name(textbook_name)
    if not collection_name:
        raise ValueError(f"教材未登记: {textbook_name}")
    return await search_by_query_in_collection(
        collection_name, search_query, chapter, limit
    )
