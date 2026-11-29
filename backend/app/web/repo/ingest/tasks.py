"""摄入任务数据访问：只做查询/写入，状态机与文件校验在 services。"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.web.models import IngestionTask

# 任务终态；重试/取消/前端轮询都按它判断
TERMINAL_STATUSES = frozenset({"succeeded", "partial", "failed", "cancelled"})
ACTIVE_STATUSES = ("queued", "running")


class IngestionTaskRepository:
    """IngestService 与后台 runner 共用的数据访问；每个操作用短会话。"""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def add_task(self, row: dict[str, Any]) -> IngestionTask:
        task = IngestionTask(**row)
        self._session.add(task)
        await self._session.flush()
        return task

    async def get_task(self, task_id: str) -> IngestionTask | None:
        return await self._session.get(IngestionTask, task_id)

    async def list_tasks(self, kb_id: str, limit: int = 20) -> list[IngestionTask]:
        statement = (
            select(IngestionTask)
            .where(IngestionTask.kb_id == kb_id)
            .order_by(IngestionTask.created_at.desc())
            .limit(limit)
        )
        return list((await self._session.execute(statement)).scalars().all())

    async def find_active_task(self, kb_id: str) -> IngestionTask | None:
        statement = (
            select(IngestionTask)
            .where(IngestionTask.kb_id == kb_id, IngestionTask.status.in_(ACTIVE_STATUSES))
            .limit(1)
        )
        return (await self._session.execute(statement)).scalar_one_or_none()

    async def update_task(self, task_id: str, fields: dict[str, Any]) -> None:
        if not fields:
            return
        statement = (
            update(IngestionTask)
            .where(IngestionTask.task_id == task_id)
            .values(**fields, updated_at=func.now())
        )
        await self._session.execute(statement)

    async def refresh_task(self, task: IngestionTask) -> None:
        await self._session.refresh(task)

    async def delete_tasks(self, kb_id: str) -> int:
        result = await self._session.execute(
            delete(IngestionTask).where(IngestionTask.kb_id == kb_id)
        )
        return int(result.rowcount or 0)

    async def fail_active_tasks(self, error: str) -> int:
        """服务重启时把 queued/running 任务标失败，避免永远卡在进行中。"""
        statement = (
            update(IngestionTask)
            .where(IngestionTask.status.in_(ACTIVE_STATUSES))
            .values(
                status="failed",
                stage="finished",
                error=error,
                finished_at=datetime.now(UTC),
                updated_at=func.now(),
            )
        )
        result = await self._session.execute(statement)
        return int(result.rowcount or 0)

    async def commit(self) -> None:
        await self._session.commit()

    async def rollback(self) -> None:
        await self._session.rollback()
