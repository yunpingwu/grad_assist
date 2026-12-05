"""助手会话路由：会话列表、历史回显与删除（只读/删除 checkpoint）。"""

from fastapi import APIRouter, Depends, Query
from starlette.responses import Response

from app.web.core.dependencies import get_current_user_id
from app.web.services import assistant as assistant_service

router = APIRouter(tags=["assistant"])


@router.get(
    "/assistant/sessions",
    summary="会话列表",
    description="列出当前用户的全部对话会话摘要（从 assistant checkpoint 读取），最近更新在前",
)
async def sessions(
    limit: int = Query(default=50, ge=1, le=100),
    user_id: int = Depends(get_current_user_id),
) -> list[dict]:
    """列出当前用户的全部对话会话摘要。"""
    return await assistant_service.sessions(user_id, limit)


@router.get(
    "/assistant/history",
    summary="会话历史",
    description="获取当前用户某会话的全部消息（从 assistant checkpoint 读取），供历史回显",
)
async def history(session_id: str, user_id: int = Depends(get_current_user_id)) -> dict:
    """获取某会话的结构化消息列表。"""
    return await assistant_service.history(session_id, user_id)


@router.delete(
    "/assistant/sessions/{session_id}",
    summary="删除会话",
    description="删除当前用户的单个对话会话（删除其全部 checkpoint）",
)
async def delete_session(session_id: str, user_id: int = Depends(get_current_user_id)) -> Response:
    """删除单个会话（幂等：会话不存在也返回 204）。"""
    await assistant_service.delete_session(session_id, user_id)
    return Response(status_code=204)
