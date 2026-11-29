"""知识库摄入路由：上传文件、查询/取消/重试摄入任务。

上传返回 202 + task_id，后台任务在进程内执行；前端轮询任务状态。这里只给
任务级计数与错误，已入库文档列表在 knowledge 路由。
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile, status
from starlette.responses import Response

from app.web.core.dependencies import (
    get_current_user_id,
    get_ingest_service,
    verify_csrf,
)
from app.web.core.rate_limit import MUTATION_LIMIT, UPLOAD_LIMIT, limiter
from app.web.schemas.responses.ingest import IngestionTaskResponse
from app.web.services.ingest import IngestService

router = APIRouter(prefix="/knowledge-bases", tags=["ingest"])


@router.post(
    "/{kb_id}/documents",
    summary="上传文档并创建摄入任务",
    description="multipart 字段名 files；返回 202 + task_id，后台解析/切分/索引",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=IngestionTaskResponse,
)
@limiter.limit(UPLOAD_LIMIT)
async def upload_documents(
    request: Request,
    kb_id: str,
    files: list[UploadFile] = File(...),
    user_id: int = Depends(get_current_user_id),
    service: IngestService = Depends(get_ingest_service),
    _: None = Depends(verify_csrf),
) -> IngestionTaskResponse:
    return IngestionTaskResponse(**await service.create_task(user_id, kb_id, files))


@router.post(
    "/{kb_id}/clear",
    summary="清空知识库内容",
    description="删除该 KB 的任务与文档明细、重置 document_count、drop collection 并删除上传产物；这是移除全部资料的入口",
    status_code=status.HTTP_204_NO_CONTENT,
)
@limiter.limit(MUTATION_LIMIT)
async def clear_base(
    kb_id: str,
    request: Request,
    user_id: int = Depends(get_current_user_id),
    service: IngestService = Depends(get_ingest_service),
    _: None = Depends(verify_csrf),
) -> Response:
    await service.clear_base(user_id, kb_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/{kb_id}/tasks",
    summary="摄入任务列表",
    description="按创建时间倒序；默认 20 条，最多 100 条",
    response_model=list[IngestionTaskResponse],
)
async def list_tasks(
    kb_id: str,
    limit: int = Query(default=20, ge=1, le=100),
    user_id: int = Depends(get_current_user_id),
    service: IngestService = Depends(get_ingest_service),
) -> list[IngestionTaskResponse]:
    items = await service.list_tasks(user_id, kb_id, limit=limit)
    return [IngestionTaskResponse(**item) for item in items]


@router.get(
    "/{kb_id}/tasks/{task_id}",
    summary="摄入任务状态",
    description="前端上传后轮询该接口；终态轮询会自动停止",
    response_model=IngestionTaskResponse,
)
async def get_task(
    kb_id: str,
    task_id: str,
    user_id: int = Depends(get_current_user_id),
    service: IngestService = Depends(get_ingest_service),
) -> IngestionTaskResponse:
    return IngestionTaskResponse(**await service.get_task(user_id, kb_id, task_id))


@router.post(
    "/{kb_id}/tasks/{task_id}/cancel",
    summary="取消摄入任务",
    description="queued/running 任务会取消；已终态任务原样返回",
    response_model=IngestionTaskResponse,
)
@limiter.limit(MUTATION_LIMIT)
async def cancel_task(
    kb_id: str,
    task_id: str,
    request: Request,
    user_id: int = Depends(get_current_user_id),
    service: IngestService = Depends(get_ingest_service),
    _: None = Depends(verify_csrf),
) -> IngestionTaskResponse:
    return IngestionTaskResponse(**await service.cancel_task(user_id, kb_id, task_id))


@router.post(
    "/{kb_id}/tasks/{task_id}/retry",
    summary="重试摄入任务",
    description="仅 failed/partial/cancelled 可重试；复用原始上传目录",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=IngestionTaskResponse,
)
@limiter.limit(MUTATION_LIMIT)
async def retry_task(
    kb_id: str,
    task_id: str,
    request: Request,
    user_id: int = Depends(get_current_user_id),
    service: IngestService = Depends(get_ingest_service),
    _: None = Depends(verify_csrf),
) -> IngestionTaskResponse:
    return IngestionTaskResponse(**await service.retry_task(user_id, kb_id, task_id))
