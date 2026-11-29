"""摄入任务 ORM（``knowledge`` schema）。

一次上传的摄入任务；文档明细不落 PG，这里只记任务级状态与计数。表结构由
``sql/init.sql`` 管理。
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import BigInteger, DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.web.models.base import Base


class IngestionTask(Base):
    __tablename__ = "ingestion_tasks"
    __table_args__ = {"schema": "knowledge"}

    task_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    kb_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("knowledge.knowledge_bases.kb_id", ondelete="CASCADE"),
    )
    owner_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("auth.users.id", ondelete="CASCADE")
    )
    status: Mapped[str] = mapped_column(String(16), default="queued", server_default="queued")
    stage: Mapped[str] = mapped_column(String(16), default="queued", server_default="queued")
    file_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    success_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    failed_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    # 重试要复用原始上传目录；work_dir 是 IR/chunks 产物目录
    upload_dir: Mapped[str] = mapped_column(Text)
    work_dir: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
        server_default=func.now(),
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
