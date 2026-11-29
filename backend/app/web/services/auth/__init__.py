"""认证域服务：注册、登录与服务端会话。"""

from app.web.services.auth.service import (
    AuthService,
    SessionContext,
    SessionResult,
    validate_password,
)

__all__ = ["AuthService", "SessionContext", "SessionResult", "validate_password"]
