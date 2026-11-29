"""摄入域服务：知识库元数据、上传/任务与教材目录。"""

from app.web.services.ingest.catalog import list_textbooks
from app.web.services.ingest.knowledge import KnowledgeService
from app.web.services.ingest.tasks import IngestService, recover_interrupted_tasks

__all__ = [
    "IngestService",
    "KnowledgeService",
    "list_textbooks",
    "recover_interrupted_tasks",
]
