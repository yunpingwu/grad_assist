"""知识库资产清理：图片与表格都在 ``kb/{kb_id}/`` 前缀下统一删除。"""

from __future__ import annotations

from app.engine.infra import minio_client


def delete_kb_assets(kb_id: str) -> int:
    """删除一个知识库的全部对象（图片 + 表格 JSON）。"""
    return minio_client.delete_prefix(f"kb/{kb_id}/")


def delete_doc_assets(kb_id: str, doc_id: str) -> int:
    """删除单个文档的图片与表格对象；object key 都以 ``kb/{kb}/{doc}/`` 开头。"""
    return minio_client.delete_prefix(f"kb/{kb_id}/{doc_id}/")
