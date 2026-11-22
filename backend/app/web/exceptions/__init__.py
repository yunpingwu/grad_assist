"""Web 层异常：基类、认证域异常与全局 handler。"""

from app.web.exceptions.auth import (
    AuthenticationRequired,
    AuthError,
    CsrfValidationFailed,
    EmailAlreadyRegistered,
    InactiveUser,
    InvalidCredentials,
    InvalidSession,
    WeakPassword,
)
from app.web.exceptions.base import AppError

__all__ = [
    "AppError",
    "AuthError",
    "AuthenticationRequired",
    "CsrfValidationFailed",
    "EmailAlreadyRegistered",
    "InactiveUser",
    "InvalidCredentials",
    "InvalidSession",
    "WeakPassword",
]
