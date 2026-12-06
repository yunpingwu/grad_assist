"""知识库数据访问：只做 SQLAlchemy 查询/写入，业务规则留在 services。"""

from __future__ import annotations

from typing import Any

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.web.models import KnowledgeBase, KnowledgeDocument


def _like_pattern(query: str) -> str:
    """把用户输入转成 ILIKE 子串模式；转义 ``%``/``_``/``\\`` 以免被当成通配符。"""
    escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


class KnowledgeRepository:
    """KnowledgeService 的数据访问依赖；一个请求一个实例。"""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def list_bases(
        self,
        owner_id: int,
        *,
        offset: int = 0,
        limit: int | None = None,
        query: str | None = None,
    ) -> list[KnowledgeBase]:
        statement = select(KnowledgeBase).where(KnowledgeBase.owner_id == owner_id)
        if query:
            pattern = _like_pattern(query)
            statement = statement.where(
                or_(
                    KnowledgeBase.name.ilike(pattern, escape="\\"),
                    KnowledgeBase.description.ilike(pattern, escape="\\"),
                )
            )
        # kb_id 兜底保证同一时间戳下分页顺序稳定，避免翻页时重复/漏项
        statement = statement.order_by(
            KnowledgeBase.updated_at.desc(), KnowledgeBase.kb_id.asc()
        ).offset(offset)
        if limit is not None:
            statement = statement.limit(limit)
        return list((await self._session.execute(statement)).scalars().all())

    async def count_bases(self, owner_id: int, *, query: str | None = None) -> int:
        statement = (
            select(func.count()).select_from(KnowledgeBase).where(KnowledgeBase.owner_id == owner_id)
        )
        if query:
            pattern = _like_pattern(query)
            statement = statement.where(
                or_(
                    KnowledgeBase.name.ilike(pattern, escape="\\"),
                    KnowledgeBase.description.ilike(pattern, escape="\\"),
                )
            )
        return int((await self._session.execute(statement)).scalar_one())

    async def sum_documents(self, owner_id: int) -> int:
        """当前用户全部 KB 的文档数合计（列表页概览用，不随搜索变化）。"""
        statement = select(
            func.coalesce(func.sum(KnowledgeBase.document_count), 0)
        ).where(KnowledgeBase.owner_id == owner_id)
        return int((await self._session.execute(statement)).scalar_one())

    async def get_base(self, kb_id: str) -> KnowledgeBase | None:
        return await self._session.get(KnowledgeBase, kb_id)

    async def find_base_by_name(self, owner_id: int, name: str) -> KnowledgeBase | None:
        statement = select(KnowledgeBase).where(
            KnowledgeBase.owner_id == owner_id, KnowledgeBase.name == name
        )
        return (await self._session.execute(statement)).scalar_one_or_none()

    async def add_base(self, row: dict[str, Any]) -> KnowledgeBase:
        base = KnowledgeBase(**row)
        self._session.add(base)
        # flush 让 (owner_id, name) 唯一约束立即生效，service 才能翻译成 409
        await self._session.flush()
        return base

    async def update_base(self, kb_id: str, fields: dict[str, Any]) -> None:
        if not fields:
            return
        statement = (
            update(KnowledgeBase)
            .where(KnowledgeBase.kb_id == kb_id)
            .values(**fields, updated_at=func.now())
        )
        await self._session.execute(statement)

    async def delete_base(self, kb_id: str) -> None:
        await self._session.execute(delete(KnowledgeBase).where(KnowledgeBase.kb_id == kb_id))

    async def list_documents(
        self,
        kb_id: str,
        *,
        offset: int = 0,
        limit: int | None = None,
    ) -> list[KnowledgeDocument]:
        statement = (
            select(KnowledgeDocument)
            .where(KnowledgeDocument.kb_id == kb_id)
            .order_by(KnowledgeDocument.updated_at.desc(), KnowledgeDocument.filename.asc())
        )
        if limit is not None:
            statement = statement.offset(offset).limit(limit)
        return list((await self._session.execute(statement)).scalars().all())

    async def count_documents(self, kb_id: str) -> int:
        statement = (
            select(func.count())
            .select_from(KnowledgeDocument)
            .where(KnowledgeDocument.kb_id == kb_id)
        )
        return int((await self._session.execute(statement)).scalar_one())

    async def delete_document(self, kb_id: str, doc_id: str) -> int:
        result = await self._session.execute(
            delete(KnowledgeDocument).where(
                KnowledgeDocument.kb_id == kb_id,
                KnowledgeDocument.doc_id == doc_id,
            )
        )
        return int(result.rowcount or 0)

    async def sync_documents(
        self,
        kb_id: str,
        doc_ids: set[str],
        filenames: dict[str, str],
        chunk_counts: dict[str, int],
    ) -> None:
        """以 Milvus 里的 doc_id 为准确认明细：缺的补、多的删、有名字的更新。

        历史文档在接入本表前已经入库，没有文件名可回溯；先用 ``历史文档 <id>``
        占位，用户重新上传同一文件时 doc_id 不变，会自动换成真实文件名。
        """
        existing = {document.doc_id: document for document in await self.list_documents(kb_id)}
        for doc_id in doc_ids:
            document = existing.get(doc_id)
            if document is None:
                self._session.add(
                    KnowledgeDocument(
                        doc_id=doc_id,
                        kb_id=kb_id,
                        filename=filenames.get(doc_id) or f"历史文档 {doc_id[:8]}",
                        chunk_count=chunk_counts.get(doc_id, 0),
                    )
                )
                continue
            if doc_id in filenames:
                document.filename = filenames[doc_id]
            if doc_id in chunk_counts:
                document.chunk_count = chunk_counts[doc_id]

        stale = set(existing) - set(doc_ids)
        if stale:
            await self._session.execute(
                delete(KnowledgeDocument).where(KnowledgeDocument.doc_id.in_(stale))
            )

    async def delete_documents(self, kb_id: str) -> int:
        result = await self._session.execute(
            delete(KnowledgeDocument).where(KnowledgeDocument.kb_id == kb_id)
        )
        return int(result.rowcount or 0)

    async def set_document_count(self, kb_id: str, count: int) -> None:
        """按 Milvus 里实际存在的 doc_id 去重数回写，避免重传/覆盖时重复计数。"""
        statement = (
            update(KnowledgeBase)
            .where(KnowledgeBase.kb_id == kb_id)
            .values(document_count=max(count, 0), updated_at=func.now())
        )
        await self._session.execute(statement)

    async def refresh_base(self, base: KnowledgeBase) -> None:
        await self._session.refresh(base)

    async def commit(self) -> None:
        await self._session.commit()

    async def rollback(self) -> None:
        await self._session.rollback()
