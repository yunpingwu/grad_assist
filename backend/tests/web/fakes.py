"""Web 层测试假件：认证仓储与知识库仓储的内存实现。"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from app.web.models import IngestionTask, KnowledgeBase, KnowledgeDocument, User, UserSession


class FakeAuthRepository:
    """与 AuthRepository 结构一致；add_* 模拟 flush 的默认值与主键回填。"""

    def __init__(self) -> None:
        self.users: list[User] = []
        self.sessions: list[UserSession] = []
        self.commit_count = 0
        self.rollback_count = 0
        self._next_user_id = 1

    async def find_user_by_email(self, email: str) -> User | None:
        return next((u for u in self.users if u.email == email), None)

    async def find_user_by_id(self, user_id: int) -> User | None:
        return next((u for u in self.users if u.id == user_id), None)

    async def add_user(self, user: User) -> None:
        now = datetime.now(UTC)
        if user.id is None:
            user.id = self._next_user_id
            self._next_user_id += 1
        if user.status is None:
            user.status = "active"
        if user.created_at is None:
            user.created_at = now
        if user.updated_at is None:
            user.updated_at = now
        self.users.append(user)

    async def find_session(self, id_hash: str) -> UserSession | None:
        return next((s for s in self.sessions if s.id_hash == id_hash), None)

    async def add_session(self, session: UserSession) -> None:
        now = datetime.now(UTC)
        if session.created_at is None:
            session.created_at = now
        if session.last_seen_at is None:
            session.last_seen_at = now
        self.sessions.append(session)

    async def commit(self) -> None:
        self.commit_count += 1

    async def rollback(self) -> None:
        self.rollback_count += 1


class FakeKnowledgeRepository:
    """与 KnowledgeRepository 结构一致的内存实现；不依赖 PG，供 service/API 测试用。"""

    def __init__(self) -> None:
        self.bases: dict[str, KnowledgeBase] = {}
        self.documents: dict[str, KnowledgeDocument] = {}
        self.commit_count = 0
        self.rollback_count = 0

    async def list_bases(
        self,
        owner_id: int,
        *,
        offset: int = 0,
        limit: int | None = None,
        query: str | None = None,
    ) -> list[KnowledgeBase]:
        items = [base for base in self.bases.values() if base.owner_id == owner_id]
        if query:
            keyword = query.lower()
            items = [
                base
                for base in items
                if keyword in base.name.lower() or keyword in base.description.lower()
            ]
        items.sort(key=lambda base: base.kb_id)
        items.sort(key=lambda base: base.updated_at, reverse=True)
        if limit is None:
            return items[offset:]
        return items[offset : offset + limit]

    async def count_bases(self, owner_id: int, *, query: str | None = None) -> int:
        return len(await self.list_bases(owner_id, query=query))

    async def sum_documents(self, owner_id: int) -> int:
        return sum(
            base.document_count for base in self.bases.values() if base.owner_id == owner_id
        )

    async def get_base(self, kb_id: str) -> KnowledgeBase | None:
        return self.bases.get(kb_id)

    async def find_base_by_name(self, owner_id: int, name: str) -> KnowledgeBase | None:
        return next(
            (
                base
                for base in self.bases.values()
                if base.owner_id == owner_id and base.name == name
            ),
            None,
        )

    async def add_base(self, row: dict[str, Any]) -> KnowledgeBase:
        now = datetime.now(UTC)
        base = KnowledgeBase(
            kb_id=row["kb_id"],
            owner_id=row["owner_id"],
            name=row["name"],
            description=row.get("description", ""),
            collection_name=row["collection_name"],
            status=row.get("status", "active"),
            document_count=row.get("document_count", 0),
            created_at=now,
            updated_at=now,
        )
        self.bases[base.kb_id] = base
        return base

    async def update_base(self, kb_id: str, fields: dict[str, Any]) -> None:
        base = self.bases[kb_id]
        for key, value in fields.items():
            setattr(base, key, value)
        base.updated_at = datetime.now(UTC)

    async def delete_base(self, kb_id: str) -> None:
        self.bases.pop(kb_id, None)
        await self.delete_documents(kb_id)

    async def list_documents(
        self,
        kb_id: str,
        *,
        offset: int = 0,
        limit: int | None = None,
    ) -> list[KnowledgeDocument]:
        items = [document for document in self.documents.values() if document.kb_id == kb_id]
        items.sort(key=lambda document: (document.updated_at, document.filename), reverse=True)
        if limit is None:
            return items[offset:]
        return items[offset : offset + limit]

    async def count_documents(self, kb_id: str) -> int:
        return sum(1 for document in self.documents.values() if document.kb_id == kb_id)

    async def sync_documents(
        self,
        kb_id: str,
        doc_ids: set[str],
        filenames: dict[str, str],
        chunk_counts: dict[str, int],
    ) -> None:
        now = datetime.now(UTC)
        existing = {
            doc_id: document
            for doc_id, document in self.documents.items()
            if document.kb_id == kb_id
        }
        for doc_id in doc_ids:
            document = existing.get(doc_id)
            if document is None:
                self.documents[doc_id] = KnowledgeDocument(
                    doc_id=doc_id,
                    kb_id=kb_id,
                    filename=filenames.get(doc_id) or f"历史文档 {doc_id[:8]}",
                    chunk_count=chunk_counts.get(doc_id, 0),
                    created_at=now,
                    updated_at=now,
                )
                continue
            if doc_id in filenames:
                document.filename = filenames[doc_id]
            if doc_id in chunk_counts:
                document.chunk_count = chunk_counts[doc_id]
            document.updated_at = now
        for doc_id in set(existing) - set(doc_ids):
            self.documents.pop(doc_id, None)

    async def delete_document(self, kb_id: str, doc_id: str) -> int:
        document = self.documents.get(doc_id)
        if document is None or document.kb_id != kb_id:
            return 0
        del self.documents[doc_id]
        return 1

    async def delete_documents(self, kb_id: str) -> int:
        doomed = [
            doc_id for doc_id, document in self.documents.items() if document.kb_id == kb_id
        ]
        for doc_id in doomed:
            del self.documents[doc_id]
        return len(doomed)

    async def set_document_count(self, kb_id: str, count: int) -> None:
        if kb_id in self.bases:
            self.bases[kb_id].document_count = max(count, 0)
            self.bases[kb_id].updated_at = datetime.now(UTC)

    async def refresh_base(self, base: KnowledgeBase) -> None:
        return None

    async def commit(self) -> None:
        self.commit_count += 1

    async def rollback(self) -> None:
        self.rollback_count += 1


class FakeIngestionTaskRepository:
    """与 IngestionTaskRepository 结构一致的内存实现。"""

    def __init__(self) -> None:
        self.tasks: dict[str, IngestionTask] = {}
        self.commit_count = 0
        self.rollback_count = 0

    async def add_task(self, row: dict[str, Any]) -> IngestionTask:
        now = datetime.now(UTC)
        task = IngestionTask(
            task_id=row["task_id"],
            kb_id=row["kb_id"],
            owner_id=row["owner_id"],
            status=row.get("status", "queued"),
            stage=row.get("stage", "queued"),
            file_count=row.get("file_count", 0),
            success_count=row.get("success_count", 0),
            failed_count=row.get("failed_count", 0),
            error=row.get("error"),
            upload_dir=row["upload_dir"],
            work_dir=row["work_dir"],
            created_at=now,
            updated_at=now,
            finished_at=None,
        )
        self.tasks[task.task_id] = task
        return task

    async def get_task(self, task_id: str) -> IngestionTask | None:
        return self.tasks.get(task_id)

    async def list_tasks(self, kb_id: str, limit: int = 20) -> list[IngestionTask]:
        items = [task for task in self.tasks.values() if task.kb_id == kb_id]
        items.sort(key=lambda task: task.created_at, reverse=True)
        return items[:limit]

    async def delete_tasks(self, kb_id: str) -> int:
        doomed = [task_id for task_id, task in self.tasks.items() if task.kb_id == kb_id]
        for task_id in doomed:
            del self.tasks[task_id]
        return len(doomed)

    async def find_active_task(self, kb_id: str) -> IngestionTask | None:
        return next(
            (
                task
                for task in self.tasks.values()
                if task.kb_id == kb_id and task.status in {"queued", "running"}
            ),
            None,
        )

    async def update_task(self, task_id: str, fields: dict[str, Any]) -> None:
        task = self.tasks.get(task_id)
        if task is None:
            return
        for key, value in fields.items():
            setattr(task, key, value)
        task.updated_at = datetime.now(UTC)

    async def refresh_task(self, task: IngestionTask) -> None:
        return None

    async def fail_active_tasks(self, error: str) -> int:
        count = 0
        now = datetime.now(UTC)
        for task in self.tasks.values():
            if task.status in {"queued", "running"}:
                task.status = "failed"
                task.stage = "finished"
                task.error = error
                task.finished_at = now
                count += 1
        return count

    async def commit(self) -> None:
        self.commit_count += 1

    async def rollback(self) -> None:
        self.rollback_count += 1
