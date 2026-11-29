"""知识库表格路由：受 session/KB 属主保护，返回 MinIO 中的完整表格 JSON。

Milvus 只存 table_id/object_key；前端或后续 read_table 工具通过这里取完整表，
避免表格正文同时散落在 chunk text 和 metadata 里。
"""

from __future__ import annotations

import re

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app.web.core.dependencies import get_current_user_id, get_knowledge_service
from app.web.exceptions.knowledge import KnowledgeTableNotFound
from app.web.services.knowledge import KnowledgeService

router = APIRouter(prefix="/kb-tables", tags=["kb-tables"])

_KB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_DOC_ID_RE = re.compile(r"^[0-9a-f]{16}$")
_TABLE_ID_RE = re.compile(r"^tbl_[0-9a-f]{16}$")


@router.get(
    "/{kb_id}/{doc_id}/{table_id}",
    summary="读取知识库完整表格",
    description="按 session + KB 属主校验后返回 MinIO 中的表格 JSON（含 text/raw_html）",
)
async def get_table(
    kb_id: str,
    doc_id: str,
    table_id: str,
    user_id: int = Depends(get_current_user_id),
    service: KnowledgeService = Depends(get_knowledge_service),
) -> JSONResponse:
    if not (
        _KB_ID_RE.fullmatch(kb_id)
        and _DOC_ID_RE.fullmatch(doc_id)
        and _TABLE_ID_RE.fullmatch(table_id)
    ):
        raise KnowledgeTableNotFound()

    data = await service.open_table(user_id, kb_id, doc_id, table_id)
    return JSONResponse(
        content=data,
        headers={"Cache-Control": "private, max-age=3600"},
    )
