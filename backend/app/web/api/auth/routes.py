"""认证路由：只做浏览器服务端会话。

登录成功后只下发 HttpOnly 会话 cookie；响应体给用户信息、CSRF 令牌和会话剩余
时间。登出等写操作必须带 ``X-CSRF-Token``。
"""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Request, status
from starlette.responses import Response

from app.web.core.cookies import clear_session_cookie, set_session_cookie
from app.web.core.dependencies import (
    get_auth_service,
    get_current_session,
    get_current_user,
    verify_auth_origin,
    verify_csrf,
)
from app.web.core.rate_limit import LOGIN_LIMIT, limiter
from app.web.models.auth import User
from app.web.schemas.requests.auth import LoginRequest, RegisterRequest
from app.web.schemas.responses.auth import AuthResponse, CsrfResponse, UserResponse
from app.web.services.auth import AuthService, SessionContext, SessionResult

router = APIRouter(prefix="/auth", tags=["auth"])


def _session_response(result: SessionResult, response: Response) -> AuthResponse:
    """登录/注册成功：session ID 只进 cookie，CSRF 令牌给前端内存态。"""
    response.headers["Cache-Control"] = "no-store"
    set_session_cookie(
        response,
        session_id=result.session_id,
        max_age=result.expires_in,
    )
    return AuthResponse(
        user=UserResponse.model_validate(result.user),
        csrf_token=result.csrf_token,
        expires_in=result.expires_in,
    )


@router.post(
    "/register",
    summary="注册",
    description="邮箱 + 密码注册并直接建立会话；session ID 通过 HttpOnly cookie 下发",
    status_code=status.HTTP_201_CREATED,
    response_model=AuthResponse,
)
@limiter.limit(LOGIN_LIMIT)
async def register(
    req: RegisterRequest,
    request: Request,
    response: Response,
    service: AuthService = Depends(get_auth_service),
    _: None = Depends(verify_auth_origin),
) -> AuthResponse:
    result = await service.register(
        email=req.email,
        password=req.password,
        nickname=req.nickname,
        user_agent=request.headers.get("user-agent"),
        ip=request.client.host if request.client else None,
    )
    return _session_response(result, response)


@router.post(
    "/login",
    summary="登录",
    description="邮箱 + 密码登录；session ID 通过 HttpOnly cookie 下发，响应体不含任何 token",
    response_model=AuthResponse,
)
@limiter.limit(LOGIN_LIMIT)
async def login(
    req: LoginRequest,
    request: Request,
    response: Response,
    service: AuthService = Depends(get_auth_service),
    _: None = Depends(verify_auth_origin),
) -> AuthResponse:
    result = await service.login(
        email=req.email,
        password=req.password,
        user_agent=request.headers.get("user-agent"),
        ip=request.client.host if request.client else None,
    )
    return _session_response(result, response)


@router.get(
    "/session",
    summary="当前会话",
    description="用 HttpOnly 会话 cookie 取当前用户、CSRF 令牌和会话剩余时间；页面刷新后用它恢复登录态",
    response_model=AuthResponse,
)
async def current_session(
    response: Response,
    context: SessionContext = Depends(get_current_session),
) -> AuthResponse:
    response.headers["Cache-Control"] = "no-store"
    expires_at = context.session.absolute_expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    expires_in = max(int((expires_at - datetime.now(UTC)).total_seconds()), 0)
    return AuthResponse(
        user=UserResponse.model_validate(context.user),
        csrf_token=context.session.csrf_token,
        expires_in=expires_in,
    )


@router.get(
    "/csrf",
    summary="CSRF 令牌",
    description="当前会话的同步令牌；前端通常在登录/会话响应里已经拿到，单独接口用于刷新页面或轮换后重新取",
    response_model=CsrfResponse,
)
async def csrf_token(
    response: Response,
    context: SessionContext = Depends(get_current_session),
) -> CsrfResponse:
    response.headers["Cache-Control"] = "no-store"
    return CsrfResponse(csrf_token=context.session.csrf_token)


@router.post(
    "/logout",
    summary="登出",
    description="校验会话与 CSRF 后撤销当前 session，并清除会话 cookie",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def logout(
    context: SessionContext = Depends(get_current_session),
    service: AuthService = Depends(get_auth_service),
    _: None = Depends(verify_csrf),
) -> Response:
    await service.revoke_session(context.session)
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    clear_session_cookie(response)
    return response


@router.get(
    "/me",
    summary="当前用户",
    description="用 HttpOnly 会话 cookie 取当前用户",
    response_model=UserResponse,
)
async def me(
    response: Response,
    user: User = Depends(get_current_user),
) -> UserResponse:
    response.headers["Cache-Control"] = "no-store"
    return UserResponse.model_validate(user)
