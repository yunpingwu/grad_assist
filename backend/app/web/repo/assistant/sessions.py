"""对话会话的只读查询：checkpoint 表在 assistant schema，业务过滤留在 Web 侧。

会话时间取 checkpoint JSONB 里的 ``ts``（LangGraph 写入的 ISO-8601 UTC）；没有独立的
``created_at`` 列。先按线程聚合出最近更新时间，再由页面层取快照拼标题与范围。
"""

from __future__ import annotations

from psycopg.rows import dict_row

from app.engine.infra.postgres_client import assistant_schema, get_assistant_pool


async def list_threads(prefix: str, limit: int = 50) -> list[dict]:
    """列出 assistant schema 中以 ``prefix`` 开头的线程，按最近 checkpoint 时间倒序。

    用 ``left(thread_id, n) = prefix`` 而不是 LIKE，避免 user_id 里的 ``%``/``_``
    被当成通配符；只取主图 checkpoint（``checkpoint_ns = ''``），排除子图。
    """
    schema = assistant_schema()
    async with get_assistant_pool().connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                f"""
                SELECT thread_id, max(checkpoint->>'ts') AS updated_at
                FROM "{schema}".checkpoints
                WHERE checkpoint_ns = '' AND left(thread_id, %s) = %s
                GROUP BY thread_id
                ORDER BY max(checkpoint->>'ts') DESC
                LIMIT %s
                """,
                (len(prefix), prefix, limit),
            )
            rows = await cur.fetchall()
    return [
        {"thread_id": str(row["thread_id"]), "updated_at": row["updated_at"]}
        for row in rows
    ]
