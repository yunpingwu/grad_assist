"""摄入域服务：知识库元数据与上传/任务。"""

from app.web.services.ingest.knowledge import KnowledgeService
from app.web.services.ingest.tasks import IngestService, recover_interrupted_tasks

__all__ = [
    "IngestService",
    "KnowledgeService",
    "recover_interrupted_tasks",
]
