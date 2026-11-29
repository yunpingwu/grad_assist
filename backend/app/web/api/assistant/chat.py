"""助手对话路由：HTTP 参数/依赖与 SSE 封装，业务逻辑见 ``services/assistant/``。"""

from fastapi import APIRouter, Depends
from starlette.responses import StreamingResponse

from app.web.core.dependencies import get_user_id
from app.web.schemas.requests.assistant import ChatRequest
from app.web.services import assistant as assistant_service

router = APIRouter(tags=["assistant"])

_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


@router.post(
    "/study/chat",
    summary="统一助手对话（含写盘确认/澄清反问续跑）",
    description="SSE 事件流：tool / thought / token / ask_confirm / ask_clarify / done / error；多轮经 session_id 续接；"
    "对停留在写盘确认的会话传 decision=approve|reject 统一放行/拒绝；"
    "对停留在澄清反问的会话传 clarify_answers 续跑",
)
async def chat(req: ChatRequest, user_id: str = Depends(get_user_id)) -> StreamingResponse:
    """统一对话入口：新问题直接跑；上轮停在写盘确认时按 decision 放行/拒绝后续跑同一线程。"""
    assistant_input, config, session_id = await assistant_service.prepare_chat(
        user_id=user_id,
        session_id=req.session_id,
        textbook_name=req.textbook_name,
        query=req.query,
        deep=req.deep,
        decision=req.decision,
        clarify_answers=(
            [a.model_dump() for a in req.clarify_answers] if req.clarify_answers is not None else None
        ),
    )
    return StreamingResponse(
        assistant_service.chat_events(assistant_input, config, session_id, req.query),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )
