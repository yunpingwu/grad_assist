"""响应模型（outbound / VO 等价物）：按域分包，只放 HTTP 出参，不继承请求模型。"""

from app.web.schemas.responses.auth import AuthResponse, CsrfResponse, UserResponse
from app.web.schemas.responses.ingest import (
    IngestionTaskResponse,
    KnowledgeBaseResponse,
    KnowledgeDocumentResponse,
)

__all__ = [
    "AuthResponse",
    "CsrfResponse",
    "IngestionTaskResponse",
    "KnowledgeBaseResponse",
    "KnowledgeDocumentResponse",
    "UserResponse",
]
