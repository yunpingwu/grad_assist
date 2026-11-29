"""数据访问层：按业务域分包，只做查询/写入，业务规则留在 services。"""

from app.web.repo.auth import AuthRepository
from app.web.repo.ingest import IngestionTaskRepository, KnowledgeRepository

__all__ = ["AuthRepository", "IngestionTaskRepository", "KnowledgeRepository"]
