"""数据访问层：只做查询/写入，业务规则留在 services。"""

from app.web.repo.auth import AuthRepository
from app.web.repo.ingest import IngestionTaskRepository
from app.web.repo.knowledge import KnowledgeRepository

__all__ = ["AuthRepository", "IngestionTaskRepository", "KnowledgeRepository"]
