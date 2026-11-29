"""问答助手域路由：对话、产物文件与会话查询。"""

from fastapi import APIRouter

from app.web.api.assistant.artifacts import router as artifacts_router
from app.web.api.assistant.chat import router as chat_router
from app.web.api.assistant.sessions import router as sessions_router

router = APIRouter()
router.include_router(chat_router)
router.include_router(artifacts_router)
router.include_router(sessions_router)

__all__ = ["router"]
