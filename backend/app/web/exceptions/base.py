"""Web 层异常基类：携带 HTTP 状态码与稳定错误码，由全局 handler 统一转 JSON。"""

from __future__ import annotations


class AppError(Exception):
    """业务异常基类；子类只声明状态码/错误码，路由不再手写 try/except。"""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str, *, headers: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.headers = headers
