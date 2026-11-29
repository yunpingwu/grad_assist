"""ORM 模型层：按业务域分包，共享同一个 ``Base``。

auth / ingest 是当前有业务表的两个域；assistant 暂时只有 checkpoint（由
LangGraph 管理），保留空域包用于后续扩展。
"""

from app.web.models.auth import User, UserSession
from app.web.models.base import Base
from app.web.models.ingest import IngestionTask, KnowledgeBase, KnowledgeDocument

__all__ = ["Base", "IngestionTask", "KnowledgeBase", "KnowledgeDocument", "User", "UserSession"]
