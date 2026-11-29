"""摄入域数据访问：知识库元数据与摄入任务。"""

from app.web.repo.ingest.knowledge import KnowledgeRepository
from app.web.repo.ingest.tasks import ACTIVE_STATUSES, TERMINAL_STATUSES, IngestionTaskRepository

__all__ = ["ACTIVE_STATUSES", "TERMINAL_STATUSES", "IngestionTaskRepository", "KnowledgeRepository"]
