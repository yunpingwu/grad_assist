"""知识库用例：属主隔离、命名唯一、集合命名与删除清理。

``knowledge.documents`` 只登记成功入库的文档名/分块数，向量与正文仍以 Milvus
为准；删除 KB 时先改 PG（事实源），再尽力 drop collection，清理失败只告警。
删除单份资料以 Milvus 的 ``doc_id`` 为键：先删向量，再删 PG 明细并重算计数，
最后尽力清理 MinIO 资产；Milvus 删除失败时保留 PG 行，用户可重试。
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
    DocumentDeleteFailed,
    InvalidKnowledgeBaseName,
    KnowledgeBaseBusy,
    KnowledgeBaseNameTaken,
    KnowledgeBaseNotFound,
    KnowledgeBaseQuotaExceeded,
    KnowledgeImageNotFound,
    KnowledgeImageUnavailable,
    KnowledgeTableNotFound,
    KnowledgeTableUnavailable,
)
from app.web.models import KnowledgeBase, KnowledgeDocument
from app.web.repo.ingest import IngestionTaskRepository, KnowledgeRepository
from app.web.services.ingest.uploads import remove_kb_files


class KnowledgeService:
    """知识库用例；一个请求一个实例，由 FastAPI 依赖按请求创建。"""

    def __init__(
        self,
        repository: KnowledgeRepository,
        tasks: IngestionTaskRepository,
    ) -> None:
        self._repository = repository
        self._tasks = tasks

    async def list_bases(
        self,
        owner_id: int,
        page: int = 1,
        page_size: int = 8,
        query: str = "",
    ) -> dict[str, Any]:
        """知识库列表：按更新时间倒序分页，``query`` 同时匹配名称与描述。

        ``total_documents`` 是不受搜索影响的全量文档合计，供页面顶部概览使用。
        """
        query = query.strip()
        total = await self._repository.count_bases(owner_id, query=query or None)
        # 删除/搜索后当前页可能越界，夹回最后一页；空结果固定第 1 页
        page_count = max(1, (total + page_size - 1) // page_size)
        page = min(page, page_count)
        offset = (page - 1) * page_size
        bases = await self._repository.list_bases(
            owner_id,
            offset=offset,
            limit=page_size,
            query=query or None,
        )
        return {
            "items": [_base_dict(base) for base in bases],
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_documents": await self._repository.sum_documents(owner_id),
        }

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

    async def list_documents(
        self,
        owner_id: int,
        kb_id: str,
        page: int = 1,
        page_size: int = 10,
    ) -> dict[str, Any]:
        """详情页资料列表：只返回已成功入库的文档，按最近更新时间倒序分页。"""
        await self._owned(owner_id, kb_id)
        total = await self._repository.count_documents(kb_id)
        # 任务完成/删除后当前页可能越界，夹回最后一页（空库固定第 1 页），避免前端停在空列表
        page_count = max(1, (total + page_size - 1) // page_size)
        page = min(page, page_count)
        offset = (page - 1) * page_size
        documents = await self._repository.list_documents(kb_id, offset=offset, limit=page_size)
        return {
            "items": [_document_dict(document) for document in documents],
            "total": total,
            "page": page,
            "page_size": page_size,
        }

    async def delete_document(self, owner_id: int, kb_id: str, doc_id: str) -> None:
        """删除一份资料：Milvus 中的 chunk 按 ``doc_id`` 过滤，PG 与资产随后清理。

        不要求 PG 明细行存在：DELETE 保持幂等，同时能清掉 Milvus 里残留的孤儿向量。
        删除期间若有摄入任务，向量会被任务重灌，因此直接拒绝。
        """
        base = await self._owned(owner_id, kb_id)
        if await self._tasks.find_active_task(kb_id) is not None:
            raise KnowledgeBaseBusy()
        try:
            await asyncio.to_thread(
                milvus_client.delete_by_field, base.collection_name, "doc_id", doc_id
            )
        except Exception as exc:
            logger.exception(f"删除资料向量失败: {kb_id}/{doc_id}: {exc}")
            raise DocumentDeleteFailed() from exc

        await self._repository.delete_document(kb_id, doc_id)
        # 计数按 PG 行数重算：Milvus 查询在删除后可能短暂读到旧快照
        remaining = await self._repository.count_documents(kb_id)
        await self._repository.set_document_count(kb_id, remaining)
        await self._repository.commit()

        try:
            await asyncio.to_thread(asset_cleanup.delete_doc_assets, kb_id, doc_id)
        except Exception as exc:
            logger.warning(f"资料资产清理失败（元数据已删除）: {kb_id}/{doc_id}: {exc}")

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
