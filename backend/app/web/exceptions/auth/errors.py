"""认证域异常：状态码与错误码集中在这里，路由/依赖只管抛出。"""

from __future__ import annotations

from app.web.exceptions.base import AppError


class AuthError(AppError):
    """认证类错误统一 401；浏览器认证靠 session cookie。"""

    status_code = 401
    code = "auth_error"

    def __init__(self, message: str = "未认证或登录已过期") -> None:
        super().__init__(message)


class AuthenticationRequired(AuthError):
    code = "authentication_required"


class InvalidCredentials(AuthError):
    code = "invalid_credentials"


class InactiveUser(AuthError):
    code = "inactive_user"


class InvalidSession(AuthError):
    code = "invalid_session"


class CsrfValidationFailed(AppError):
    status_code = 403
    code = "csrf_validation_failed"

    def __init__(self) -> None:
        super().__init__("CSRF 校验失败")


class EmailAlreadyRegistered(AppError):
    status_code = 409
    code = "email_already_registered"

    def __init__(self) -> None:
        super().__init__("邮箱已注册")


class WeakPassword(AppError):
    status_code = 400
    code = "weak_password"
