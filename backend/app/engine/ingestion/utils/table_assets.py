"""知识库表格资产：完整表格存 MinIO，Milvus 只留引用与表注。

表格正文是可检索文本，但完整表（尤其 raw_html/合并单元格）不适合塞进
Milvus 的 VARCHAR metadata。这里统一把完整表序列化为 JSON 资产，
metadata 只保留 table_id/object_key/caption/format/行列数，避免两套存储混用。
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from app.engine.infra import minio_client

_TABLE_PREFIX = "tables"


def table_id_for(kb_id: str, doc_id: str, chunk_id: str) -> str:
    """表格资产 ID：包含 kb/doc，避免跨文档同名表格互相覆盖。"""
    digest = hashlib.sha1(f"{kb_id}:{doc_id}:{chunk_id}".encode()).hexdigest()[:16]
    return f"tbl_{digest}"


def build_table_key(kb_id: str, doc_id: str, table_id: str) -> str:
    """表格 JSON 的 object key：``kb/{kb_id}/{doc_id}/tables/{table_id}.json``。"""
    return f"kb/{kb_id}/{doc_id}/{_TABLE_PREFIX}/{table_id}.json"


def upload_table(chunk: dict[str, Any], kb_id: str, doc_id: str) -> dict[str, str]:
    """把完整表格上传 MinIO，返回写回 metadata.table 的引用字段。

    payload 保留 text + raw_html + 表注/行列数，Milvus 行只拿到 table_id/object_key；
    同一 table_id 已存在则跳过，重灌幂等。
    """
    table_meta = dict((chunk.get("metadata") or {}).get("table") or {})
    chunk_id = str(chunk.get("chunk_id") or "")
    table_id = table_id_for(kb_id, doc_id, chunk_id)
    object_key = build_table_key(kb_id, doc_id, table_id)
    payload = {
        "table_id": table_id,
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "heading_path": list(chunk.get("heading_path") or []),
        "caption": table_meta.get("caption"),
        "format": table_meta.get("format", "markdown"),
        "text": str(chunk.get("text") or ""),
        "raw_html": table_meta.get("raw_html"),
        "n_rows": table_meta.get("n_rows"),
        "n_cols": table_meta.get("n_cols"),
        "page_start": chunk.get("page_start"),
        "page_end": chunk.get("page_end"),
    }
    minio_client.ensure_bucket()
    if not minio_client.exists(object_key):
        minio_client.put_bytes(
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            object_key,
            content_type="application/json; charset=utf-8",
        )
    return {"table_id": table_id, "object_key": object_key}


def prune_doc_tables(kb_id: str, doc_id: str, keep: set[str]) -> int:
    """重灌后删除该 doc 下不再被引用的旧表格对象。"""
    return minio_client.prune_prefix(f"kb/{kb_id}/{doc_id}/{_TABLE_PREFIX}/", keep)


def load_table(object_key: str) -> dict[str, Any]:
    """按 object_key 读回完整表格 JSON；供后续 read_table 工具/路由使用。"""
    obj = minio_client.open_object(object_key)
    if obj is None:
        raise FileNotFoundError(f"表格不存在: {object_key}")
    try:
        data = obj.read()
    finally:
        close = getattr(obj, "close", None)
        if close is not None:
            close()
        release = getattr(obj, "release_conn", None)
        if release is not None:
            release()
    return json.loads(data)
