"""认证域异常：状态码与错误码集中在这里，路由/依赖只管抛出。"""

from app.web.exceptions.auth.errors import (
    AuthenticationRequired,
    AuthError,
    CsrfValidationFailed,
    EmailAlreadyRegistered,
    InactiveUser,
    InvalidCredentials,
    InvalidSession,
    WeakPassword,
)

__all__ = [
    "AuthError",
    "AuthenticationRequired",
    "CsrfValidationFailed",
    "EmailAlreadyRegistered",
    "InactiveUser",
    "InvalidCredentials",
    "InvalidSession",
    "WeakPassword",
]
