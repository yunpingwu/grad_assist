"""认证响应模型（HTTP 出参）。

浏览器登录只返回用户、CSRF 令牌和会话剩余时间；session ID 本身只通过
HttpOnly cookie 传递，绝不出现在响应体里。
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    nickname: str | None = None
    created_at: datetime


class AuthResponse(BaseModel):
    user: UserResponse
    csrf_token: str
    expires_in: int


class CsrfResponse(BaseModel):
    csrf_token: str
