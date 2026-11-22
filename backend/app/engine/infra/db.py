"""应用表（auth / knowledge）的 SQLAlchemy 异步引擎与会话。

与 ``postgres_client.py`` 的 checkpoint 连接池分开：
- checkpoint 用 ``psycopg_pool.AsyncConnectionPool``，是 LangGraph ``AsyncPostgresSaver``
  的硬性要求，SQLAlchemy 无法替代；
- 业务表用 SQLAlchemy ``AsyncEngine``，自带连接池与 ``pool_pre_ping``，事务语义也更自然。

两个池都指向同一个 ``POSTGRES_URI``，但职责不同。启动时先开 checkpoint 池、再初始化
应用引擎；退出时反序释放。池大小由 ``PostgresSettings`` 分别配置，避免两边同时扩容
把 PostgreSQL 的 ``max_connections`` 吃满。
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.engine.config import postgres_config
from app.engine.core import logger

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def _async_dsn(uri: str) -> str:
    """把 psycopg 风格的 DSN 转成 SQLAlchemy async 方言。

    项目现有配置是 ``postgresql://...``；SQLAlchemy 的 psycopg 异步方言要求
    ``postgresql+psycopg://...``。已经是目标方言时原样返回，避免重复拼接。
    """
    if uri.startswith("postgresql+psycopg://"):
        return uri
    for prefix in ("postgresql://", "postgres://"):
        if uri.startswith(prefix):
            return "postgresql+psycopg://" + uri[len(prefix) :]
    raise ValueError(f"不支持的 PostgreSQL DSN: {uri!r}")


def init_engine() -> AsyncEngine:
    """创建应用表引擎（幂等，仅创建连接池，不建立连接）。"""
    global _engine, _session_factory
    if _engine is not None:
        return _engine

    _engine = create_async_engine(
        _async_dsn(postgres_config.uri),
        pool_size=postgres_config.app_pool_size,
        max_overflow=postgres_config.app_pool_max_overflow,
        pool_timeout=postgres_config.app_pool_timeout,
        pool_pre_ping=True,
        pool_recycle=1800,
        echo=False,
        connect_args={"application_name": "grad_assist_app"},
    )
    _session_factory = async_sessionmaker(
        _engine,
        expire_on_commit=False,
        autoflush=False,
    )
    logger.info(
        "SQLAlchemy 应用引擎已创建"
        f"（pool_size={postgres_config.app_pool_size}, "
        f"max_overflow={postgres_config.app_pool_max_overflow}）"
    )
    return _engine


def get_engine() -> AsyncEngine:
    """取应用引擎；未初始化时给出明确错误。"""
    if _engine is None:
        raise RuntimeError("SQLAlchemy 引擎尚未初始化（应在 FastAPI lifespan 中调用 init_engine）")
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """取会话工厂；未初始化时给出明确错误。"""
    if _session_factory is None:
        raise RuntimeError("SQLAlchemy 会话工厂尚未初始化（应在 FastAPI lifespan 中调用 init_engine）")
    return _session_factory


async def get_session() -> AsyncIterator[AsyncSession]:
    """FastAPI 依赖：每个请求一个会话。

    提交由 service 显式完成；这里只负责异常回滚与关闭，避免「依赖层偷偷 commit」
    让事务边界变得不可见。
    """
    async with get_session_factory()() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


async def dispose_engine() -> None:
    """释放连接池（幂等）。"""
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None
        logger.info("SQLAlchemy 应用引擎已释放")
