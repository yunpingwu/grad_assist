"""请求模型（inbound / DTO 等价物）：只放 HTTP 入参校验。"""

from app.web.schemas.requests.auth import LoginRequest, RegisterRequest
from app.web.schemas.requests.chat import ChatRequest, ClarifyAnswerRequest
from app.web.schemas.requests.knowledge import (
    KnowledgeBaseCreateRequest,
    KnowledgeBaseUpdateRequest,
)

__all__ = [
    "ChatRequest",
    "ClarifyAnswerRequest",
    "KnowledgeBaseCreateRequest",
    "KnowledgeBaseUpdateRequest",
    "LoginRequest",
    "RegisterRequest",
]
