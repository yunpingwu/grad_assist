"""认证 cookie：只放不透明 session ID，CSRF 令牌走响应体同步令牌。

会话 cookie 固定 ``Path=/``，因为业务接口都要认证；生产可用 ``__Host-`` 前缀，
它要求 Secure、Path=/ 且不设 Domain（启动时由 lifecycle 校验）。
"""

from __future__ import annotations

from starlette.responses import Response

from app.engine.config import auth_config


def set_session_cookie(response: Response, *, session_id: str, max_age: int) -> None:
    response.set_cookie(
        key=auth_config.session_cookie_name,
        value=session_id,
        max_age=max_age,
        httponly=True,
        secure=auth_config.cookie_secure,
        samesite=auth_config.cookie_samesite,
        path="/",
        domain=auth_config.cookie_domain or None,
    )


def clear_session_cookie(response: Response) -> None:
    """登出时清除会话 cookie；path/domain 必须与设置时一致。"""
    response.delete_cookie(
        key=auth_config.session_cookie_name,
        path="/",
        domain=auth_config.cookie_domain or None,
        secure=auth_config.cookie_secure,
        httponly=True,
        samesite=auth_config.cookie_samesite,
    )
