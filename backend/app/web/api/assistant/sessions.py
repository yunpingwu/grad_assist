"""助手会话路由：会话列表、历史回显与删除（只读/删除 checkpoint）。"""

from fastapi import APIRouter, Depends
from starlette.responses import Response

from app.web.core.dependencies import get_user_id
from app.web.exceptions.assistant import MissingSessionId, MissingTextbookName
from app.web.services import assistant as assistant_service

router = APIRouter(tags=["assistant"])


@router.get(
    "/sessions",
    summary="会话列表",
    description="按知识库列出当前用户的对话会话摘要（从 study checkpoint 读取），最近更新在前，排除资料任务线程",
)
async def sessions(textbook_name: str | None = None, user_id: str = Depends(get_user_id)) -> list[dict]:
    """列出当前用户某知识库的全部对话会话摘要（基于 study schema 的 checkpoints 表，倒序）。"""
    if not textbook_name:
        raise MissingTextbookName()
    return await assistant_service.sessions(textbook_name, user_id)


@router.get(
    "/history",
    summary="会话历史",
    description="获取当前用户某会话的全部消息（从 study checkpoint 读取），供历史回显",
)
async def history(session_id: str | None = None, user_id: str = Depends(get_user_id)) -> list[dict]:
    """获取某会话的结构化消息列表。"""
    if not session_id:
        raise MissingSessionId()
    return await assistant_service.history(session_id, user_id)


@router.delete(
    "/sessions/{session_id}",
    summary="删除会话",
    description="删除当前用户的单个对话会话（删除其全部 checkpoint）",
)
async def delete_session(session_id: str, user_id: str = Depends(get_user_id)) -> Response:
    """删除单个会话（幂等：会话不存在也返回 204）。"""
    if not session_id:
        raise MissingSessionId()
    await assistant_service.delete_session(session_id, user_id)
    return Response(status_code=204)
