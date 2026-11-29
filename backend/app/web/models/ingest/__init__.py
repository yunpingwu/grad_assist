"""摄入域 ORM：知识库元数据、入库文档与摄入任务。"""

from app.web.models.ingest.knowledge import KnowledgeBase, KnowledgeDocument
from app.web.models.ingest.tasks import IngestionTask

__all__ = ["IngestionTask", "KnowledgeBase", "KnowledgeDocument"]
