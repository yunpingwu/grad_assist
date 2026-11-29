"""认证域数据库模型：浏览器服务端会话（``auth`` schema）。

一次登录对应一行；主键是原始 session ID 的 SHA-256。不存明文 session ID
（数据库泄露不能直接拿来当 cookie），也不存 access/refresh token：BFF 形态下
服务端只需要知道「这个浏览器会话属于谁」。
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import BigInteger, DateTime, ForeignKey, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.web.models.base import Base


class UserSession(Base):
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
