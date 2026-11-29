"""FastAPI 身份依赖：只认浏览器服务端 session。

没有匿名回退，也没有其他令牌分支：请求必须带 HttpOnly session cookie，服务端
查 ``auth.sessions`` 后得到用户。session 失效一律 401。
"""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.engine.config import auth_config
from app.web.db.postgres import get_session
from app.web.exceptions.auth import (
    AuthenticationRequired,
    CsrfValidationFailed,
    InvalidSession,
)
from app.web.models.auth import User
from app.web.repo.auth import AuthRepository
from app.web.repo.ingest import IngestionTaskRepository
from app.web.repo.knowledge import KnowledgeRepository
from app.web.services.auth import AuthService, SessionContext
from app.web.services.ingest import IngestService
from app.web.services.knowledge import KnowledgeService


def get_auth_service(
    session: Annotated[AsyncSession, Depends(get_session)],
) -> AuthService:
    return AuthService(AuthRepository(session))


async def get_current_session(
    request: Request,
    service: Annotated[AuthService, Depends(get_auth_service)],
) -> SessionContext:
    """从 cookie 解析当前 session；SSE 长请求前释放只读事务。"""
    session_id = request.cookies.get(auth_config.session_cookie_name)
    if not session_id:
        raise AuthenticationRequired()

    context = await service.authenticate_session(session_id)
    if context is None:
        raise InvalidSession()

    # SSE 请求可能持续数分钟；认证只读事务必须在这里结束，别占着连接池
    await service.release_read_transaction()
    return context


async def get_current_user(
    context: Annotated[SessionContext, Depends(get_current_session)],
) -> User:
    return context.user


def get_current_user_id(user: Annotated[User, Depends(get_current_user)]) -> int:
    return user.id


def get_knowledge_service(
    session: Annotated[AsyncSession, Depends(get_session)],
) -> KnowledgeService:
    """知识库用例依赖；测试里替换本依赖即可注入内存仓储。"""
    return KnowledgeService(KnowledgeRepository(session))


def get_ingest_service(
    session: Annotated[AsyncSession, Depends(get_session)],
) -> IngestService:
    """摄入任务依赖；KB 与任务仓储共用一个请求会话。"""
    return IngestService(KnowledgeRepository(session), IngestionTaskRepository(session))


def verify_csrf(
    request: Request,
    context: Annotated[SessionContext, Depends(get_current_session)],
) -> None:
    """同步令牌校验：登录/会话响应下发的 token 必须与请求头一致。

    按字节比较：``compare_digest`` 对含非 ASCII 的 ``str`` 会抛 TypeError，
    请求头是客户端可控的，不能让畸形值把 403 变成 500。
    """
    expected = context.session.csrf_token
    provided = request.headers.get(auth_config.csrf_header_name)
    if not provided or not secrets.compare_digest(
        expected.encode("utf-8"), provided.encode("utf-8")
    ):
        raise CsrfValidationFailed()


def verify_auth_origin(request: Request) -> None:
    """登录/注册：浏览器带 Origin 时必须在 CORS 白名单内。

    这两条路由还没有 session 可绑定 CSRF；Origin 校验挡掉跨站表单/脚本伪造登录
    （登录 CSRF）。非浏览器客户端通常不带 Origin，照常放行。
    """
    origin = request.headers.get("origin")
    if origin is not None and origin not in auth_config.cors_origin_list:
        raise CsrfValidationFailed()


async def get_user_id(
    context: Annotated[SessionContext, Depends(get_current_session)],
) -> str:
    """旧 study/textbook 路由的字符串身份。"""
    return str(context.user.id)
