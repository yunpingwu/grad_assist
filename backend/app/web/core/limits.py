"""HTTP 请求体大小预检。

FastAPI 会在进入路由前解析 multipart，单靠服务里的流式计数挡不住已经落盘的
超大请求；这里先看 Content-Length 快速拒绝。chunked 请求没有长度头，仍应由
反向代理（nginx client_max_body_size）兜底。
"""

from __future__ import annotations

from fastapi import Request
from fastapi.responses import JSONResponse

from app.engine.config import knowledge_config


async def enforce_request_size(request: Request, call_next):
    raw = request.headers.get("content-length")
    if raw:
        try:
            length = int(raw)
        except ValueError:
            length = 0
        limit = knowledge_config.max_request_mb * 1024 * 1024
        if length > limit:
            return JSONResponse(
                status_code=413,
                content={
                    "detail": f"请求体超过 {knowledge_config.max_request_mb}MB 上限",
                    "code": "request_too_large",
                },
            )
    return await call_next(request)
