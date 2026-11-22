"""Web 层测试假件：认证仓储的内存实现。"""

from __future__ import annotations

from datetime import UTC, datetime

from app.web.models.auth import User, UserSession


class FakeAuthRepository:
    """与 AuthRepository 结构一致；add_* 模拟 flush 的默认值与主键回填。"""

    def __init__(self) -> None:
        self.users: list[User] = []
        self.sessions: list[UserSession] = []
        self.commit_count = 0
        self.rollback_count = 0
        self._next_user_id = 1

    async def find_user_by_email(self, email: str) -> User | None:
        return next((u for u in self.users if u.email == email), None)

    async def find_user_by_id(self, user_id: int) -> User | None:
        return next((u for u in self.users if u.id == user_id), None)

    async def add_user(self, user: User) -> None:
        now = datetime.now(UTC)
        if user.id is None:
            user.id = self._next_user_id
            self._next_user_id += 1
        if user.status is None:
            user.status = "active"
        if user.created_at is None:
            user.created_at = now
        if user.updated_at is None:
            user.updated_at = now
        self.users.append(user)

    async def find_session(self, id_hash: str) -> UserSession | None:
        return next((s for s in self.sessions if s.id_hash == id_hash), None)

    async def add_session(self, session: UserSession) -> None:
        now = datetime.now(UTC)
        if session.created_at is None:
            session.created_at = now
        if session.last_seen_at is None:
            session.last_seen_at = now
        self.sessions.append(session)

    async def commit(self) -> None:
        self.commit_count += 1

    async def rollback(self) -> None:
        self.rollback_count += 1
