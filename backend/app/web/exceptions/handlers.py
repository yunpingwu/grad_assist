"""全局异常映射：``AppError`` → JSON ``{detail, code}``；路由不重复写状态码映射。"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded

from app.web.exceptions.base import AppError


def register_exception_handlers(app: FastAPI) -> None:
    """注册 Web 层异常处理器；测试里自建 FastAPI 时也要调用。"""

    @app.exception_handler(AppError)
    async def _handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "code": exc.code},
            headers=exc.headers,
        )

    @app.exception_handler(RateLimitExceeded)
    async def _handle_rate_limit(_request: Request, _exc: RateLimitExceeded) -> JSONResponse:
        # 与 AppError 保持同一 JSON 形状，前端错误提示不用区分来源
        return JSONResponse(
            status_code=429,
            content={"detail": "请求过于频繁，请稍后再试", "code": "rate_limit_exceeded"},
            headers={"Retry-After": "60"},
        )
