"""认证业务服务：注册、登录与服务端会话。

登录后只把不透明 session ID 写进 HttpOnly cookie，服务端保存它的 SHA-256、
CSRF 令牌和过期/撤销状态。没有其他令牌通道。

数据访问由 ``AuthRepository`` 负责；本层只做业务规则与事务边界。事务由 service
显式 commit，路由不碰 session/repo。
"""

from __future__ import annotations

import asyncio
import hashlib
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy.exc import IntegrityError

from app.engine.config import auth_config
from app.web.core.security import (
    BCRYPT_MAX_PASSWORD_BYTES,
    dummy_hash,
    hash_password,
    verify_password,
)
from app.web.exceptions.auth import (
    EmailAlreadyRegistered,
    InactiveUser,
    InvalidCredentials,
    WeakPassword,
)
from app.web.models.auth import User, UserSession
from app.web.repo.auth import AuthRepository


@dataclass(frozen=True)
class SessionResult:
    user: User
    session_id: str
    csrf_token: str
    expires_in: int


@dataclass(frozen=True)
class SessionContext:
    user: User
    session: UserSession


def _ensure_utc(value: datetime) -> datetime:
    """测试假件或 SQLite 可能给 naive datetime；比较前统一按 UTC 处理。"""
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def validate_password(password: str) -> None:
    """密码策略：最短按配置；最长按 bcrypt 的 72 字节上限，避免静默截断。"""
    if len(password) < auth_config.password_min_length:
        raise WeakPassword(f"密码至少 {auth_config.password_min_length} 位")
    if len(password.encode("utf-8")) > BCRYPT_MAX_PASSWORD_BYTES:
        raise WeakPassword(f"密码不能超过 {BCRYPT_MAX_PASSWORD_BYTES} 字节")


class AuthService:
    """认证用例；一个请求一个实例，由 FastAPI 依赖按请求创建。"""

    def __init__(self, repository: AuthRepository) -> None:
        self._repository = repository

    async def register(
        self,
        *,
        email: str,
        password: str,
        nickname: str | None,
        user_agent: str | None = None,
        ip: str | None = None,
    ) -> SessionResult:
        email = email.strip().lower()
        validate_password(password)
        if await self._repository.find_user_by_email(email) is not None:
            # 先查一次是为了给出友好提示；并发窗口由唯一约束兜底
            raise EmailAlreadyRegistered()

        password_hash = await asyncio.to_thread(hash_password, password)
        user = User(email=email, password_hash=password_hash, nickname=nickname)
        try:
            await self._repository.add_user(user)
        except IntegrityError as exc:
            await self._repository.rollback()
            raise EmailAlreadyRegistered() from exc

        result = await self._issue_session(user, user_agent=user_agent, ip=ip)
        await self._repository.commit()
        return result

    async def login(
        self,
        *,
        email: str,
        password: str,
        user_agent: str | None = None,
        ip: str | None = None,
    ) -> SessionResult:
        user = await self._authenticate(email=email, password=password)
        result = await self._issue_session(user, user_agent=user_agent, ip=ip)
        await self._repository.commit()
        return result

    async def authenticate_session(self, session_id: str) -> SessionContext | None:
        """校验不透明 session ID；无效/过期/已撤销/用户被禁用都返回 None。

        会话有效时按 ``session_touch_interval_seconds`` 滑动续期，避免每个请求
        都写库；绝对过期时间不续，登出/封禁仍能立即失效。
        """
        if not session_id:
            return None

        stored = await self._repository.find_session(
            hashlib.sha256(session_id.encode("utf-8")).hexdigest()
        )
        if stored is None:
            return None

        now = datetime.now(UTC)
        if (
            stored.revoked_at is not None
            or _ensure_utc(stored.absolute_expires_at) <= now
            or _ensure_utc(stored.idle_expires_at) <= now
        ):
            return None

        user = await self._repository.find_user_by_id(stored.user_id)
        if user is None or user.status != "active":
            return None

        last_seen = _ensure_utc(stored.last_seen_at)
        if (now - last_seen).total_seconds() >= auth_config.session_touch_interval_seconds:
            stored.last_seen_at = now
            stored.idle_expires_at = min(
                now + timedelta(minutes=auth_config.session_idle_minutes),
                _ensure_utc(stored.absolute_expires_at),
            )
            await self._repository.commit()

        return SessionContext(user=user, session=stored)

    async def revoke_session(self, session: UserSession) -> None:
        """登出：标记撤销并提交；重复调用保持幂等。"""
        if session.revoked_at is not None:
            return
        session.revoked_at = datetime.now(UTC)
        await self._repository.commit()

    async def release_read_transaction(self) -> None:
        """认证查询结束后结束事务，避免 SSE 长连接把数据库连接占住。

        ``expire_on_commit=False``，所以用 commit 而不是 rollback：rollback 会
        过期已加载的 User 属性，后续同步访问会触发 async lazy load。
        """
        await self._repository.commit()

    async def _authenticate(self, *, email: str, password: str) -> User:
        email = email.strip().lower()
        user = await self._repository.find_user_by_email(email)
        # 用户不存在也走一次 verify，避免响应时间差暴露邮箱是否存在；
        # dummy_hash 首次计算是 bcrypt 哈希，放线程池，别阻塞事件循环
        target_hash = (
            user.password_hash if user is not None else await asyncio.to_thread(dummy_hash)
        )
        ok = await asyncio.to_thread(verify_password, password, target_hash)
        if user is None or not ok:
            raise InvalidCredentials("邮箱或密码错误")
        if user.status != "active":
            raise InactiveUser("账号已禁用")
        return user

    async def _issue_session(
        self, user: User, *, user_agent: str | None, ip: str | None
    ) -> SessionResult:
        now = datetime.now(UTC)
        absolute_expires_at = now + timedelta(days=auth_config.session_absolute_days)
        idle_expires_at = min(
            now + timedelta(minutes=auth_config.session_idle_minutes),
            absolute_expires_at,
        )
        session_id = secrets.token_urlsafe(32)
        csrf_token = secrets.token_urlsafe(32)
        await self._repository.add_session(
            UserSession(
                id_hash=hashlib.sha256(session_id.encode("utf-8")).hexdigest(),
                user_id=user.id,
                csrf_token=csrf_token,
                last_seen_at=now,
                idle_expires_at=idle_expires_at,
                absolute_expires_at=absolute_expires_at,
                user_agent=(user_agent or "")[:255] or None,
                ip=(ip or "")[:64] or None,
            )
        )
        return SessionResult(
            user=user,
            session_id=session_id,
            csrf_token=csrf_token,
            expires_in=int((absolute_expires_at - now).total_seconds()),
        )
