"""摄入任务响应模型（HTTP 出参）。"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class IngestionTaskResponse(BaseModel):
    task_id: str
    kb_id: str
    status: str
    stage: str
    file_count: int
    success_count: int
    failed_count: int
    error: str | None = None
    created_at: datetime
    updated_at: datetime
    finished_at: datetime | None = None
