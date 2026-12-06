"""知识库 Milvus 存储访问：章节结构、混合检索请求与命中后的代码块补拉。

底层通用操作（集合管理、批量写入）见 ``infra/milvus_client.py``；检索只认
Web 层解析出的 collection 名，不再维护教材名注册表。
"""

from __future__ import annotations

from cachetools import TTLCache
from pymilvus import AnnSearchRequest, WeightedRanker
from pymilvus.exceptions import (
    ConnectError,
    ConnectionConfigException,
    ConnectionNotExistException,
    MilvusException,
    MilvusUnavailableException,
)

from app.engine.core import logger
from app.engine.core.decorators import retry
from app.engine.infra import milvus_client

# 视为「瞬时故障」可重试的 Milvus 异常：连接类 + 服务端不可用。
# 业务错误（集合不存在 / 参数错误等）不在其中，直接抛出不浪费重试。
RETRYABLE_MILVUS_EXCEPTIONS = (
    MilvusException,
    MilvusUnavailableException,
    ConnectError,
    ConnectionConfigException,
    ConnectionNotExistException,
)


# 检索重试配置：attempts=3、退避 0.4→0.8→1.6s，覆盖网络抖动与 Milvus 瞬时不可用
RETRY_SEARCH = dict(attempts=3, base_delay=0.4, max_delay=3.0, exceptions=RETRYABLE_MILVUS_EXCEPTIONS)


# 章节结构缓存：全表扫描结果（知识库入库后不变），进程级 10 分钟 TTL，
# 超过进程寿命即失效重扫——TTL 内存缓存放热数据足够，不需要磁盘层。
_CHAPTERS_CACHE_TTL = 600.0
_chapters_cache = TTLCache(maxsize=64, ttl=_CHAPTERS_CACHE_TTL)


def escape_expr_value(value: str) -> str:
    """转义 Milvus 表达式中的字符串字面量值。

    Milvus 布尔表达式仅支持 JSON 风格转义（\\\\ " / b f n r t），值里出现的
    反斜杠（如小节标题 ``\\* 8.5.4 ...``）与双引号都会导致解析失败，须先转义
    反斜杠、再转义双引号（顺序不可颠倒）。
    """
    return value.replace("\\", "\\\\").replace('"', '\\"')


def list_chapters(collection_name: str) -> list[dict]:
    """列出指定 collection 的章节结构（按首次出现顺序去重），进程内 10 分钟 TTL。"""
    cached = _chapters_cache.get(collection_name)
    if cached is not None:
        return cached

    chapters = _scan_chapters(collection_name)
    _chapters_cache[collection_name] = chapters
    return chapters


def _scan_chapters(collection_name: str) -> list[dict]:
    """全表扫描 KB collection 的 heading_path，按首个层级聚合成章/节。"""
    client = milvus_client.get_client()
    chapter_order: list[str] = []
    sections_by_chapter: dict[str, list[str]] = {}
    iterator = client.query_iterator(
        collection_name,
        filter="",
        batch_size=100,
        output_fields=["heading_path"],
    )
    while True:
        try:
            batch = iterator.next()
        except StopIteration:
            break
        if not batch:
            break
        for row in batch:
            path = (row.get("heading_path") or "").strip()
            if not path:
                continue
            parts = [part.strip() for part in path.split(">") if part.strip()]
            if not parts:
                continue
            chapter = parts[0]
            section = " > ".join(parts[1:])
            if chapter not in sections_by_chapter:
                sections_by_chapter[chapter] = []
                chapter_order.append(chapter)
            if section and section not in sections_by_chapter[chapter]:
                sections_by_chapter[chapter].append(section)

    logger.info(f"collection {collection_name} 章节结构: {len(chapter_order)} 章")
    return [{"chapter": ch, "sections": sections_by_chapter[ch]} for ch in chapter_order]


# ── 混合检索 ──────────────────────────────────────────────

# 向量字段名（与 ingestion/utils/knowledge_store.py 的 collection schema 保持一致）
DENSE_FIELD = "embedding"
SPARSE_FIELD = "sparse_embedding"

# KB collection 的物理字段（无 chapter/section，用 heading_path 表示位置）
KB_SEARCH_OUTPUT_FIELDS = [
    "text",
    "heading_path",
    "metadata_json",
    "block_type",
    "doc_id",
    "chunk_index",
    "page_start",
    "page_end",
]


def create_hybrid_search_requests(
    dense_vector: list[float],
    sparse_vector: dict[int, float],
    limit: int = 10,
    expr: str | None = None,
) -> list[AnnSearchRequest]:
    """构造 dense（COSINE）+ sparse（IP）两路混合检索请求，顺序与权重一一对应。"""
    if not dense_vector:
        raise ValueError("dense_vector 不能为空")
    if not sparse_vector:
        raise ValueError("sparse_vector 不能为空")

    return [
        AnnSearchRequest(
            # pymilvus 3.0 的 prepare 会对 data 逐实体调用 len()，
            # 稠密向量需以「列表套向量」形式传入，裸一维列表会触发 len(float) 错误
            data=[dense_vector],
            anns_field=DENSE_FIELD,
            param={"metric_type": "COSINE", "params": {"nprobe": 16}},
            limit=limit,
            expr=expr or "",
        ),
        AnnSearchRequest(
            # 同理，稀疏向量需以「列表套字典」形式传入
            data=[sparse_vector],
            anns_field=SPARSE_FIELD,
            param={"metric_type": "IP"},
            limit=limit,
            expr=expr or "",
        ),
    ]


@retry(**RETRY_SEARCH, name="milvus_hybrid_search")
def hybrid_search(
    dense_vector: list[float],
    sparse_vector: dict[int, float],
    collection_name: str,
    *,
    expr: str | None = None,
    limit: int = 5,
    weights: tuple[float, float] = (0.8, 0.2),
    output_fields: list[str] | None = None,
) -> list[dict]:
    """用已算好的 dense/sparse 向量做混合检索，返回 TOP 命中列表。

    ``weights`` 是 WeightedRanker 的 (dense, sparse) 权重，eval/rag 借此对齐
    不同配置；``output_fields`` 缺省取 KB collection 的字段集。
    """
    reqs = create_hybrid_search_requests(
        dense_vector=dense_vector,
        sparse_vector=sparse_vector,
        # 底层单路召回数至少覆盖融合返回数：快速路径 limit=5 时维持 10 条（原状），
        # 深度路径评测扩候选池（limit≥10）时按池子大小扩容，精排才有候选空间
        limit=max(limit, 10),
        expr=expr,
    )
    client = milvus_client.get_client()
    if not client:
        raise ValueError("Milvus 客户端无法连接")
    res = client.hybrid_search(
        collection_name=collection_name,
        reqs=reqs,
        ranker=WeightedRanker(*weights),
        limit=limit,
        output_fields=output_fields or KB_SEARCH_OUTPUT_FIELDS,
    )
    return res[0]


def query_heading_codes(
    collection_name: str,
    heading_path: str,
    limit: int = 20,
) -> list[dict]:
    """查询同一 heading_path 下的代码块，供召回后补全正文配码。"""
    client = milvus_client.get_client()
    safe_path = escape_expr_value(heading_path)
    expr = f'block_type == "code" and heading_path == "{safe_path}"'
    return client.query(
        collection_name,
        filter=expr,
        output_fields=["id", "text", "heading_path", "block_type"],
        limit=limit,
    )
