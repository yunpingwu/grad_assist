"""会话列表与历史回显：只读 checkpoint，不碰图执行。"""

from __future__ import annotations

from app.engine.core.message_sources import is_summary_message
from app.engine.core.safety import strip_boundary
from app.engine.infra.postgres_client import list_thread_ids
from app.web.services.study.lifecycle import get_checkpointer, get_graph

CHAT_THREAD_MARKER = ":study:"  # 资料任务线程前缀标记，用于会话列表排除


async def sessions(textbook_name: str, user_id: str) -> list[dict]:
    """列出当前用户某教材的全部对话会话摘要（基于 study schema 的 checkpoints 表，倒序）。"""
    prefix = f"{user_id}:"
    thread_ids = [t for t in await list_thread_ids(prefix) if CHAT_THREAD_MARKER not in t]
    items: list[dict] = []
    for tid in thread_ids:
        snapshot = await get_graph().aget_state({"configurable": {"thread_id": tid}})
        values = snapshot.values or {}
        if values.get("textbook_name") != textbook_name:
            continue
        # 会话压缩注入的整篇回顾不是用户说的话：连同工具消息/中间轮次一起挡在计数与「最后问题」之外
        messages = [m for m in values.get("messages", []) if not is_summary_message(m)]
        # 会话条目数只统计可回显的消息（用户 + 最终回答），过滤工具消息/中间轮次
        chat_count = sum(
            1
            for m in messages
            if m.type == "human" or (m.type == "ai" and not getattr(m, "tool_calls", None))
        )
        last_user = next((m for m in reversed(messages) if m.type == "human"), None)
        items.append(
            {
                "session_id": tid.split(":", 1)[1],  # 返回裸 session_id，前端按当前登录用户使用
                "updated_at": snapshot.created_at or "",
                "message_count": chat_count,
                # 返回最新用户问题原文；截断等展示整形由前端负责
                "last_question": str(last_user.content) if last_user else "",
            }
        )
    items.sort(key=lambda s: s["updated_at"], reverse=True)
    return items


def build_history(messages: list) -> list[dict]:
    """把线程消息整成前端回显结构：用户 + 最终回答，思考与工具结果折进 steps。

    工具步骤优先取 ``artifact`` 原文；压缩回顾跳过，被压掉的历史仍照常回显。
    """
    items: list[dict] = []
    pending_steps: list[dict] = []
    for m in messages:
        if is_summary_message(m):
            continue
        if m.type == "human":
            items.append({"role": "user", "content": str(m.content)})
        elif m.type == "ai":
            reasoning = getattr(m, "reasoning_content", None)
            if not reasoning:
                reasoning = (getattr(m, "additional_kwargs", {}) or {}).get("reasoning_content")
            # 带 tool_calls 的中间回合：推理也进时间线（穿插在工具结果之前）
            if reasoning:
                pending_steps.append({"type": "thought", "content": str(reasoning)})
            if getattr(m, "tool_calls", None):
                continue  # 中间的工具调用回合，不单独展示
            items.append({"role": "assistant", "content": str(m.content), "steps": pending_steps[:]})
            pending_steps = []
        elif m.type == "tool":
            tm_name = getattr(m, "name", None)
            if tm_name:
                artifact = getattr(m, "artifact", None) or {}
                # artifact 是干净原文；无 artifact 的工具（网页/文件等）剥掉边界标记再回显
                content = artifact.get("content") or strip_boundary(str(m.content))
                pending_steps.append({"type": "tool", "name": tm_name, "content": str(content)})
    return items


async def history(session_id: str, user_id: str) -> list[dict]:
    """获取某会话的结构化消息列表。"""
    snapshot = await get_graph().aget_state({"configurable": {"thread_id": f"{user_id}:{session_id}"}})
    return build_history((snapshot.values or {}).get("messages", []))


async def delete_session(session_id: str, user_id: str) -> None:
    """删除单个会话（幂等：会话不存在也视为成功）。"""
    await get_checkpointer().adelete_thread(f"{user_id}:{session_id}")
