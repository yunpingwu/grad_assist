"""知识库路由：KB CRUD 与已入库文档列表。

文档名/分块数由摄入任务结束后同步到 ``knowledge.documents``；上传与任务进度在
ingest 路由。身份只认服务端 session（``get_current_user_id``，int）；所有读接口
按属主过滤，写接口额外校验 CSRF。
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request, status
from starlette.responses import Response

from app.web.core.dependencies import (
    get_current_user_id,
    get_knowledge_service,
    verify_csrf,
)
from app.web.core.rate_limit import MUTATION_LIMIT, limiter
from app.web.schemas.requests.ingest import (
    KnowledgeBaseCreateRequest,
    KnowledgeBaseUpdateRequest,
)
from app.web.schemas.responses.ingest import (
    KnowledgeBasePageResponse,
    KnowledgeBaseResponse,
    KnowledgeDocumentPageResponse,
)
from app.web.services.ingest import KnowledgeService

router = APIRouter(prefix="/knowledge-bases", tags=["knowledge"])


def _base_response(data: dict) -> KnowledgeBaseResponse:
    return KnowledgeBaseResponse(**data)


@router.get(
    "",
    summary="分页列出当前用户的知识库",
    description="按更新时间倒序，默认每页 8 条；q 同时匹配名称与描述；只返回当前用户自己的知识库",
    response_model=KnowledgeBasePageResponse,
)
async def list_bases(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=8, ge=1, le=100),
    q: str = Query(default="", max_length=100),
    user_id: int = Depends(get_current_user_id),
    service: KnowledgeService = Depends(get_knowledge_service),
) -> KnowledgeBasePageResponse:
    return KnowledgeBasePageResponse(
        **await service.list_bases(user_id, page=page, page_size=page_size, query=q)
    )


@router.post(
    "",
    summary="创建知识库",
    description="名称在同一用户下唯一；collection 名由 kb_id 确定性生成，首次摄入时按需创建",
    status_code=status.HTTP_201_CREATED,
    response_model=KnowledgeBaseResponse,
)
@limiter.limit(MUTATION_LIMIT)
async def create_base(
    req: KnowledgeBaseCreateRequest,
    request: Request,
    user_id: int = Depends(get_current_user_id),
    service: KnowledgeService = Depends(get_knowledge_service),
    _: None = Depends(verify_csrf),
) -> KnowledgeBaseResponse:
    return _base_response(
        await service.create_base(user_id, req.name, req.description)
    )


@router.get(
    "/{kb_id}",
    summary="知识库详情",
    description="只允许属主访问；别人的 kb_id 统一返回 404",
    response_model=KnowledgeBaseResponse,
)
async def get_base(
    kb_id: str,
    user_id: int = Depends(get_current_user_id),
    service: KnowledgeService = Depends(get_knowledge_service),
) -> KnowledgeBaseResponse:
    return _base_response(await service.get_base(user_id, kb_id))


@router.get(
    "/{kb_id}/documents",
    summary="分页列出知识库文档",
    description="只返回已成功入库的文档名与分块数；按更新时间倒序，默认每页 10 条",
    response_model=KnowledgeDocumentPageResponse,
)
async def list_documents(
    kb_id: str,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    user_id: int = Depends(get_current_user_id),
    service: KnowledgeService = Depends(get_knowledge_service),
) -> KnowledgeDocumentPageResponse:
    return KnowledgeDocumentPageResponse(
        **await service.list_documents(user_id, kb_id, page=page, page_size=page_size)
    )


@router.delete(
    "/{kb_id}/documents/{doc_id}",
    summary="删除知识库内的一份资料",
    description="按 doc_id 先删 Milvus 向量，再删 PG 明细、重算文档数并清理 MinIO 资产；幂等",
    status_code=status.HTTP_204_NO_CONTENT,
)
@limiter.limit(MUTATION_LIMIT)
async def delete_document(
    kb_id: str,
    doc_id: str,
    request: Request,
    user_id: int = Depends(get_current_user_id),
    service: KnowledgeService = Depends(get_knowledge_service),
    _: None = Depends(verify_csrf),
) -> Response:
    await service.delete_document(user_id, kb_id, doc_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.patch(
    "/{kb_id}",
    summary="更新知识库",
    description="PATCH 语义：只改传入的 name/description；名称冲突返回 409",
    response_model=KnowledgeBaseResponse,
)
@limiter.limit(MUTATION_LIMIT)
async def update_base(
    kb_id: str,
    req: KnowledgeBaseUpdateRequest,
    request: Request,
    user_id: int = Depends(get_current_user_id),
    service: KnowledgeService = Depends(get_knowledge_service),
    _: None = Depends(verify_csrf),
) -> KnowledgeBaseResponse:
    return _base_response(
        await service.update_base(
            user_id,
            kb_id,
            name=req.name,
            description=req.description,
        )
    )


@router.delete(
    "/{kb_id}",
    summary="删除知识库",
    description="删除 PG 元数据（文档级联）后尽力 drop 对应的 Milvus collection",
    status_code=status.HTTP_204_NO_CONTENT,
)
@limiter.limit(MUTATION_LIMIT)
async def delete_base(
    kb_id: str,
    request: Request,
    user_id: int = Depends(get_current_user_id),
    service: KnowledgeService = Depends(get_knowledge_service),
    _: None = Depends(verify_csrf),
) -> Response:
    await service.delete_base(user_id, kb_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
