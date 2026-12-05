"""对话图的初始化与单例访问：AsyncPostgresSaver 只能在运行中的事件循环内构造。"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg_pool import AsyncConnectionPool

from app.engine.assistant.graph import build_graph

# AsyncPostgresSaver 构造时要求当前线程有运行中的事件循环，所以图和 checkpointer
# 不能在 import 阶段创建；由 FastAPI lifespan 调用 init_graph 完成初始化与建表。
checkpointer: AsyncPostgresSaver | None = None
assistant_graph: Any | None = None


def init_graph(pool: AsyncConnectionPool) -> None:
    """在 lifespan 内装配图：独立 assistant schema，避免与摄入图 thread 冲突。"""
    global checkpointer, assistant_graph
    checkpointer = AsyncPostgresSaver(pool)
    assistant_graph = build_graph(checkpointer=checkpointer)


async def setup_checkpointer() -> None:
    """首次启动建 checkpoint 表（幂等；迁移里有并发建索引，连接必须是 autocommit）。"""
    if checkpointer is None:
        raise RuntimeError("assistant checkpointer 尚未初始化")
    await checkpointer.setup()


def get_graph() -> Any:
    """取已装配的图；未初始化时给出明确错误，避免 None 上的属性错误。"""
    if assistant_graph is None:
        raise RuntimeError("assistant_graph 尚未初始化（应在 FastAPI lifespan 中调用 init_graph）")
    return assistant_graph


def get_checkpointer() -> AsyncPostgresSaver:
    if checkpointer is None:
        raise RuntimeError("assistant checkpointer 尚未初始化")
    return checkpointer
