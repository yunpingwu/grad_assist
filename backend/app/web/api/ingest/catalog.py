"""已入库教材目录路由：兼容旧前端的 ``/list`` 与开发探针的教材名解析。

旧 ``/upload``、``/resolve`` 已随旧摄入链路删除；新 KB 走 ``/knowledge-bases``。
"""

from fastapi import APIRouter, Depends, Query
from starlette.responses import JSONResponse

from app.web.core.dependencies import get_user_id
from app.web.services.ingest import catalog as catalog_service

router = APIRouter(tags=["catalog"])


@router.get("/list", summary="获取所有教材", description="获取所有教材（教材库全局共享，不按用户隔离），支持分页")
async def get_all_textbooks(
    page: int = Query(1, ge=1, description="页码，从 1 开始"),
    page_size: int = Query(8, ge=1, le=100, description="每页条数"),
    user_id: str = Depends(get_user_id),
):
    """分页获取教材目录。"""
    return JSONResponse(catalog_service.list_textbooks(page=page, page_size=page_size))
