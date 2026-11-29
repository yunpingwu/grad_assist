"""对话会话的只读查询：checkpoint 表在 study schema，业务过滤留在 Web 侧。

连接池生命周期归 ``engine.infra.postgres_client``；这里只写会话列表需要的 SQL，
避免把 Web 查询塞进 infra。
"""

from __future__ import annotations

from psycopg.rows import dict_row

from app.engine.infra.postgres_client import get_study_pool, study_schema


async def list_thread_ids(prefix: str) -> list[str]:
    """列出 study schema 中以 ``prefix`` 开头的 thread_id（会话列表用）。

    用 ``left(thread_id, n) = prefix`` 而不是 LIKE，避免 user_id 里的 ``%``/``_``
    被当成通配符。
    """
    schema = study_schema()
    async with get_study_pool().connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                f'SELECT DISTINCT thread_id FROM "{schema}".checkpoints WHERE left(thread_id, %s) = %s',
                (len(prefix), prefix),
            )
            rows = await cur.fetchall()
    return [str(row["thread_id"]) for row in rows]
