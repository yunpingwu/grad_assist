"""认证数据访问：只做 SQLAlchemy 查询/写入，不掺业务判断。"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.web.models.auth import User, UserSession


class AuthRepository:
    """AuthService 的数据访问依赖；一个请求一个实例。"""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def find_user_by_email(self, email: str) -> User | None:
        result = await self._session.execute(select(User).where(User.email == email))
        return result.scalar_one_or_none()

    async def find_user_by_id(self, user_id: int) -> User | None:
        return await self._session.get(User, user_id)

    async def add_user(self, user: User) -> None:
        self._session.add(user)
        # flush 让唯一约束立即生效，service 才能把 IntegrityError 翻译成 EmailAlreadyRegistered
        await self._session.flush()

    async def find_session(self, id_hash: str) -> UserSession | None:
        return await self._session.get(UserSession, id_hash)

    async def add_session(self, session: UserSession) -> None:
        self._session.add(session)
        await self._session.flush()

    async def commit(self) -> None:
        await self._session.commit()

    async def rollback(self) -> None:
        await self._session.rollback()
