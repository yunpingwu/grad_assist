"""认证域数据库模型（``auth`` schema）。

浏览器认证使用服务端会话：cookie 里只放不透明 session ID，服务端存它的
SHA-256 与过期/撤销状态。这样登出、封禁、改密都能立即生效，不依赖令牌的
短期过期窗口。

时间字段同时给 Python 默认值与 server_default：flush 后对象上就有值，序列化
响应时不用再查一次库；``server_default`` 兜住绕过 ORM 的写入。
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import BigInteger, DateTime, ForeignKey, String, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """认证域 ORM 基类；表结构由 ``sql/init.sql`` 管理，进程内不建表。"""


class User(Base):
    __tablename__ = "users"
    __table_args__ = {"schema": "auth"}

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    nickname: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="active", server_default="active")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
        server_default=func.now(),
    )


class UserSession(Base):
    """一次登录对应一行；主键是原始 session ID 的 SHA-256。

    不存明文 session ID（数据库泄露不能直接拿来当 cookie），也不存 access/refresh
    token：BFF 形态下服务端只需要知道「这个浏览器会话属于谁」。
    """

    __tablename__ = "sessions"
    __table_args__ = {"schema": "auth"}

    id_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("auth.users.id", ondelete="CASCADE"), index=True
    )
    # CSRF 同步令牌，登录时随机生成；前端从登录/会话响应里取，写请求回传请求头
    csrf_token: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        server_default=func.now(),
    )
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        server_default=func.now(),
    )
    idle_expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    absolute_expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # 仅作审计/展示，不参与安全判断（IP/UA 都可伪造）
    user_agent: Mapped[str | None] = mapped_column(String(255), nullable=True)
    ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
