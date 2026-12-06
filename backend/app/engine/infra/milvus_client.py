"""Milvus 连接与通用读写：只保留客户端生命周期和 schema 无关的操作。

知识库 collection 的字段/索引定义在 ``engine.ingestion.utils.knowledge_store``；
检索侧的章节聚合与混合检索请求见 ``engine.assistant.search.store``。
"""

import threading

from pymilvus import MilvusClient

from app.engine.config import milvus_config
from app.engine.core import logger

_client: MilvusClient | None = None
_client_lock = threading.Lock()


def get_client() -> MilvusClient:
    """延迟初始化进程级 MilvusClient 单例（公共访问器）。

    ``_client`` 是实现细节；外部只通过本函数或通用存储函数使用连接。
    双检锁保证多线程首次并发调用不会创建多个客户端。
    """
    global _client
    if _client is not None:
        return _client
    with _client_lock:
        if _client is None:
            token = milvus_config.token or None
            _client = MilvusClient(uri=milvus_config.uri, token=token)
            logger.info(f"Milvus 已连接: {milvus_config.uri}")
    return _client


# ── 连接管理 ──────────────────────────────────────────────


def connect_milvus() -> None:
    """连接 Milvus（幂等，重复调用复用单例）。"""
    get_client()


def disconnect_milvus() -> None:
    """断开 Milvus（幂等）。"""
    global _client
    with _client_lock:
        if _client is not None:
            _client.close()
            _client = None
            logger.info("Milvus 已断开")


# ── 数据集合管理 ──────────────────────────────────────────────


def collection_exists(collection_name: str) -> bool:
    return get_client().has_collection(collection_name)


def load_collection(collection_name: str) -> None:
    """幂等加载集合到内存（检索前必须加载）。"""
    get_client().load_collection(collection_name)


def list_indexes(collection_name: str) -> list[str]:
    """列出集合的索引名列表；空列表表示尚无索引定义。"""
    return get_client().list_indexes(collection_name)


def batch_insert(collection_name: str, rows: list[dict], *, flush: bool = True) -> int:
    """批量插入，返回实际插入行数。"""
    if not rows:
        return 0
    client = get_client()
    result = client.insert(collection_name, rows)
    if flush:
        client.flush(collection_name)
    count = int(result.get("insert_count", len(rows)))
    logger.info(f"插入 {count} 行")
    return count


def flush_collection(collection_name: str) -> None:
    get_client().flush(collection_name)


def delete_by_expr(collection_name: str, expr: str) -> None:
    if not expr:
        return
    get_client().delete(collection_name, filter=expr)
    logger.info(f"集合 {collection_name} 已按条件删除: {expr}")


def delete_by_field(collection_name: str, field: str, value: str) -> None:
    """按标量字段等值删除；值按 Milvus 布尔表达式规则转义，避免正文里的引号破坏表达式。"""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    delete_by_expr(collection_name, f'{field} == "{escaped}"')


def _field_counts(collection_name: str, field: str) -> dict[str, int]:
    """扫描标量字段并统计每个值出现次数；一次扫描供 distinct/count 复用。

    不用 query_iterator：它偶尔拿不到 mvccTs，刚 flush 的数据会漏读；普通 query
    带 limit/offset 分批更稳。单批 16384 是 Milvus 常见上限。
    """
    if not collection_exists(collection_name):
        return {}
    client = get_client()
    counts: dict[str, int] = {}
    batch_size = 16384
    offset = 0
    while True:
        rows = client.query(
            collection_name,
            filter="",
            output_fields=[field],
            limit=batch_size,
            offset=offset,
            timeout=10,
        )
        for row in rows:
            value = str(row.get(field) or "")
            if value:
                counts[value] = counts.get(value, 0) + 1
        if len(rows) < batch_size:
            break
        offset += batch_size
        if offset >= batch_size * 16:
            logger.warning(f"分字段扫描达到分批上限，可能截断: {collection_name}")
            break
    return counts


def distinct_values(collection_name: str, field: str) -> set[str]:
    """按指定标量字段去重并返回全部值；KB 的 doc_id 集合用本函数。"""
    return set(_field_counts(collection_name, field))


def count_by_field(collection_name: str, field: str) -> dict[str, int]:
    """按标量字段分组计数；KB 用 ``field="doc_id"`` 同时得到文档集合与分块数。"""
    return _field_counts(collection_name, field)


def count_distinct(collection_name: str, field: str) -> int:
    """按指定标量字段去重计数；保留给只需要计数的调用方。"""
    return len(distinct_values(collection_name, field))


def drop_collection(collection_name: str) -> None:
    """删除集合（重建用）"""
    client = get_client()
    if client.has_collection(collection_name):
        client.drop_collection(collection_name)
        logger.info(f"集合 {collection_name} 已删除")
