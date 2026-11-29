"""摄入域请求模型：知识库创建/更新。"""

from app.web.schemas.requests.ingest.knowledge import (
    KnowledgeBaseCreateRequest,
    KnowledgeBaseUpdateRequest,
)

__all__ = ["KnowledgeBaseCreateRequest", "KnowledgeBaseUpdateRequest"]
