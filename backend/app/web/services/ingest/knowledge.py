"""知识库用例：属主隔离、命名唯一、集合命名与删除清理。

``knowledge.documents`` 只登记成功入库的文档名/分块数，向量与正文仍以 Milvus
为准；删除 KB 时先改 PG（事实源），再尽力 drop collection，清理失败只告警。
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from sqlalchemy.exc import IntegrityError

from app.engine.config import knowledge_config
from app.engine.core import logger
from app.engine.core.knowledge import knowledge_collection_name_for_kb
from app.engine.infra import milvus_client, minio_client
from app.engine.ingestion.utils import asset_cleanup, images, table_assets
from app.web.exceptions.ingest import (
    InvalidKnowledgeBaseName,
    KnowledgeBaseNameTaken,
    KnowledgeBaseNotFound,
    KnowledgeBaseQuotaExceeded,
    KnowledgeImageNotFound,
    KnowledgeImageUnavailable,
    KnowledgeTableNotFound,
    KnowledgeTableUnavailable,
)
from app.web.models import KnowledgeBase, KnowledgeDocument
from app.web.repo.ingest import KnowledgeRepository
from app.web.services.ingest.uploads import remove_kb_files


class KnowledgeService:
    """知识库用例；一个请求一个实例，由 FastAPI 依赖按请求创建。"""

    def __init__(self, repository: KnowledgeRepository) -> None:
        self._repository = repository

    async def list_bases(self, owner_id: int) -> list[dict[str, Any]]:
        bases = await self._repository.list_bases(owner_id)
        return [_base_dict(base) for base in bases]

    async def get_base(self, owner_id: int, kb_id: str) -> dict[str, Any]:
        return _base_dict(await self._owned(owner_id, kb_id))

    async def get_scope(self, owner_id: int, kb_id: str) -> dict[str, Any]:
        """助手对话用：返回已校验属主的 KB 检索范围（含物理 collection 名）。"""
        base = await self._owned(owner_id, kb_id)
        return {
            "kb_id": base.kb_id,
            "name": base.name,
            "collection_name": base.collection_name,
            "document_count": base.document_count,
        }

    async def list_documents(self, owner_id: int, kb_id: str) -> list[dict[str, Any]]:
        """详情页资料列表；只返回已成功入库的文档。"""
        await self._owned(owner_id, kb_id)
        return [_document_dict(document) for document in await self._repository.list_documents(kb_id)]

    async def open_image(self, owner_id: int, kb_id: str, doc_id: str, filename: str) -> Any:
        """按属主校验后打开 MinIO 图片对象；对象不存在统一当 404。"""
        await self._owned(owner_id, kb_id)
        object_key = images.build_kb_image_key(kb_id, doc_id, filename)
        try:
            obj = await asyncio.to_thread(minio_client.open_object, object_key)
        except Exception as exc:
            logger.exception(f"读取知识库图片失败: {object_key}: {exc}")
            raise KnowledgeImageUnavailable() from exc
        if obj is None:
            raise KnowledgeImageNotFound()
        return obj

    async def open_table(self, owner_id: int, kb_id: str, doc_id: str, table_id: str) -> dict[str, Any]:
        """按属主校验后读取 MinIO 中的完整表格 JSON。"""
        await self._owned(owner_id, kb_id)
        object_key = table_assets.build_table_key(kb_id, doc_id, table_id)
        try:
            return await asyncio.to_thread(table_assets.load_table, object_key)
        except FileNotFoundError as exc:
            raise KnowledgeTableNotFound() from exc
        except Exception as exc:
            logger.exception(f"读取知识库表格失败: {object_key}: {exc}")
            raise KnowledgeTableUnavailable() from exc

    async def create_base(self, owner_id: int, name: str, description: str) -> dict[str, Any]:
        name = name.strip()
        if not name:
            raise InvalidKnowledgeBaseName()
        if await self._repository.count_bases(owner_id) >= knowledge_config.max_bases_per_user:
            raise KnowledgeBaseQuotaExceeded(knowledge_config.max_bases_per_user)
        if await self._repository.find_base_by_name(owner_id, name) is not None:
            raise KnowledgeBaseNameTaken()

        kb_id = f"kb_{uuid.uuid4().hex[:16]}"
        row = {
            "kb_id": kb_id,
            "owner_id": owner_id,
            "name": name,
            "description": description.strip(),
            # 物理 collection 由 kb_id 确定性生成；首次摄入时按需创建
            "collection_name": knowledge_collection_name_for_kb(kb_id),
        }
        try:
            base = await self._repository.add_base(row)
        except IntegrityError as exc:
            # 并发创建同名 KB 时靠唯一约束兜底；先查后插只是友好提示
            await self._repository.rollback()
            raise KnowledgeBaseNameTaken() from exc
        await self._repository.commit()
        return _base_dict(base)

    async def update_base(
        self,
        owner_id: int,
        kb_id: str,
        *,
        name: str | None,
        description: str | None,
    ) -> dict[str, Any]:
        base = await self._owned(owner_id, kb_id)
        fields: dict[str, Any] = {}
        if name is not None:
            name = name.strip()
            if not name:
                raise InvalidKnowledgeBaseName()
            if name != base.name and await self._repository.find_base_by_name(owner_id, name):
                raise KnowledgeBaseNameTaken()
            fields["name"] = name
        if description is not None:
            fields["description"] = description.strip()

        if fields:
            try:
                await self._repository.update_base(kb_id, fields)
            except IntegrityError as exc:
                await self._repository.rollback()
                raise KnowledgeBaseNameTaken() from exc
            await self._repository.commit()
            await self._repository.refresh_base(base)

        return _base_dict(base)

    async def delete_base(self, owner_id: int, kb_id: str) -> None:
        base = await self._owned(owner_id, kb_id)
        await self._repository.delete_base(kb_id)
        await self._repository.commit()
        try:
            milvus_client.drop_collection(base.collection_name)
        except Exception as exc:
            logger.warning(
                f"Milvus collection 清理失败（元数据已删除）: {base.collection_name}: {exc}"
            )
        try:
            await asyncio.to_thread(remove_kb_files, base.owner_id, kb_id)
        except Exception as exc:
            logger.warning(f"上传目录清理失败（元数据已删除）: {kb_id}: {exc}")
        try:
            await asyncio.to_thread(asset_cleanup.delete_kb_assets, kb_id)
        except Exception as exc:
            logger.warning(f"MinIO 图片清理失败（元数据已删除）: {kb_id}: {exc}")

    async def _owned(self, owner_id: int, kb_id: str) -> KnowledgeBase:
        base = await self._repository.get_base(kb_id)
        if base is None or base.owner_id != owner_id:
            # 别人的 KB 也返回 404，避免泄露资源是否存在
            raise KnowledgeBaseNotFound()
        return base


def _document_dict(document: KnowledgeDocument) -> dict[str, Any]:
    return {
        "doc_id": document.doc_id,
        "filename": document.filename,
        "chunk_count": document.chunk_count,
        "created_at": document.created_at,
        "updated_at": document.updated_at,
    }


def _base_dict(base: KnowledgeBase) -> dict[str, Any]:
    return {
        "id": base.kb_id,
        "name": base.name,
        "description": base.description,
        "status": base.status,
        "document_count": base.document_count,
        "created_at": base.created_at,
        "updated_at": base.updated_at,
    }
