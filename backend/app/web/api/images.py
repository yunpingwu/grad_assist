"""知识库图片路由：受 session 保护的根相对路径，浏览器 <img> 直接加载。

模型只看到 ``/kb-images/{kb_id}/{doc_id}/{filename}``，看不到 MinIO endpoint。
路径里的文件名是内容 hash，内容不变即可长期缓存；每次请求仍按 KB 属主校验，
避免把私有知识库图片变成公开静态资源。
"""

from __future__ import annotations

import mimetypes
import re
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, Depends
from starlette.responses import StreamingResponse

from app.web.core.dependencies import get_current_user_id, get_knowledge_service
from app.web.exceptions.knowledge import KnowledgeImageNotFound
from app.web.services.knowledge import KnowledgeService

router = APIRouter(prefix="/kb-images", tags=["kb-images"])

# kb_id 由创建接口生成；doc_id 是 sha1[:16]；filename 是内容 sha1[:16] + 图片后缀
_KB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_DOC_ID_RE = re.compile(r"^[0-9a-f]{16}$")
_FILENAME_RE = re.compile(r"^[0-9a-f]{16}\.(?:jpg|jpeg|png|gif|webp|bmp|tif|tiff)$")


def _iter_object(obj: Any) -> Iterator[bytes]:
    """把 MinIO 响应流转成 SSE 无关的字节流，结束时释放连接。"""
    try:
        yield from obj.stream(64 * 1024)
    finally:
        close = getattr(obj, "close", None)
        if close is not None:
            close()
        release = getattr(obj, "release_conn", None)
        if release is not None:
            release()


@router.get(
    "/{kb_id}/{doc_id}/{filename}",
    summary="读取知识库图片",
    description="按 session + KB 属主校验后从 MinIO 流式返回；文件名是内容 hash，可长缓存",
    response_class=StreamingResponse,
)
async def get_image(
    kb_id: str,
    doc_id: str,
    filename: str,
    user_id: int = Depends(get_current_user_id),
    service: KnowledgeService = Depends(get_knowledge_service),
) -> StreamingResponse:
    if not (
        _KB_ID_RE.fullmatch(kb_id)
        and _DOC_ID_RE.fullmatch(doc_id)
        and _FILENAME_RE.fullmatch(filename)
    ):
        # 非法路径一律 404，不泄露 KB/对象是否存在
        raise KnowledgeImageNotFound()

    obj = await service.open_image(user_id, kb_id, doc_id, filename)
    # 内容 hash 让路径稳定，但图片属于私有 KB：浏览器缓存不宜过长，
    # 避免同一浏览器切换账号后仍能看到上一个用户的缓存图。
    headers = {
        "Cache-Control": "private, max-age=3600",
        "X-Content-Type-Options": "nosniff",
    }
    length = getattr(obj, "headers", {}).get("Content-Length")
    if length:
        headers["Content-Length"] = str(length)
    media_type = (
        getattr(obj, "headers", {}).get("Content-Type")
        or mimetypes.guess_type(filename)[0]
        or "application/octet-stream"
    )
    return StreamingResponse(_iter_object(obj), media_type=media_type, headers=headers)
