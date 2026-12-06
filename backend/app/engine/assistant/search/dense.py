"""知识库混合召回：按 Web 层解析出的 collection 做 dense + sparse 两路搜索。

检索只认 ``collection_name``：教材名注册表随旧评测一起下线，助手与 eval/rag
都直接调用 ``*_in_collection``。章节过滤走 KB 的 ``heading_path`` 前缀。
"""

from __future__ import annotations

from app.engine.assistant.search.store import escape_expr_value, hybrid_search
from app.engine.core import logger
from app.engine.ml.embedding import agenerate_embeddings
from app.engine.trace import stage


def heading_path_expr(chapter: str | None) -> str | None:
    """KB collection 的章节过滤：heading_path 前缀匹配（如「第3章」）。"""
    if not chapter:
        return None
    return f'heading_path like "{escape_expr_value(chapter)}%"'


async def search_by_vectors_in_collection(
    collection_name: str,
    dense_vec: list[float],
    sparse_vec: dict[int, float],
    limit: int = 5,
    *,
    expr: str | None = None,
    output_fields: list[str] | None = None,
) -> list[dict]:
    """用已算好的 dense/sparse 向量在指定 collection 做混合检索。

    ``expr`` 传 heading_path 前缀表达式；``output_fields`` 指定该 collection
    实际存在的字段（KB 与旧评测数据的字段集不同）。
    """
    with stage("milvus_search_ms"):
        return hybrid_search(
            dense_vec,
            sparse_vec,
            collection_name,
            expr=expr,
            limit=limit,
            output_fields=output_fields,
        )


async def search_by_query_in_collection(
    collection_name: str,
    search_query: str,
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
        limit,
        expr=expr,
        output_fields=output_fields,
    )
