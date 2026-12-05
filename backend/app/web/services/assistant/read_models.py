"""会话列表与历史回显：只读 checkpoint，不碰图执行。"""

from __future__ import annotations

from app.engine.core.message_sources import is_summary_message
from app.engine.core.safety import strip_boundary
from app.web.repo.assistant import list_threads
from app.web.services.assistant.lifecycle import get_checkpointer, get_graph

# 侧栏标题的最大长度；完整问题仍在历史消息里
_TITLE_MAX = 60


def _title_of(messages: list) -> str:
    """取首条用户提问作为会话标题；没有则返回「新对话」。"""
    first = next((m for m in messages if m.type == "human"), None)
    if first is None:
        return "新对话"
    text = str(first.content).strip().replace("\n", " ")
    if not text:
        return "新对话"
    return text[:_TITLE_MAX] + ("…" if len(text) > _TITLE_MAX else "")


async def sessions(user_id: int, limit: int = 50) -> list[dict]:
    """列出当前用户的全部对话会话摘要（按 checkpoint 最近更新时间倒序）。"""
    prefix = f"{user_id}:"
    items: list[dict] = []
    for thread in await list_threads(prefix, limit):
        tid = thread["thread_id"]
        snapshot = await get_graph().aget_state({"configurable": {"thread_id": tid}})
        values = snapshot.values or {}
        # 会话压缩注入的整篇回顾不是用户说的话：连同工具消息/中间轮次一起挡在计数与标题之外
        messages = [m for m in values.get("messages", []) if not is_summary_message(m)]
        chat_count = sum(
            1
            for m in messages
            if m.type == "human" or (m.type == "ai" and not getattr(m, "tool_calls", None))
        )
        last_user = next((m for m in reversed(messages) if m.type == "human"), None)
        items.append(
            {
                "session_id": tid.split(":", 1)[1],  # 返回裸 session_id，前端按当前登录用户使用
                "title": _title_of(messages),
                "updated_at": thread.get("updated_at") or snapshot.created_at or "",
                "message_count": chat_count,
                "last_question": str(last_user.content) if last_user else "",
                "kb_id": values.get("kb_id"),
                "kb_name": values.get("kb_name"),
            }
        )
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


async def history(session_id: str, user_id: int) -> dict:
    """获取某会话的结构化消息列表与知识库范围。"""
    snapshot = await get_graph().aget_state({"configurable": {"thread_id": f"{user_id}:{session_id}"}})
    values = snapshot.values or {}
    return {
        "messages": build_history(values.get("messages", [])),
        "kb_id": values.get("kb_id"),
        "kb_name": values.get("kb_name"),
    }


async def delete_session(session_id: str, user_id: int) -> None:
    """删除单个会话（幂等：会话不存在也视为成功）。"""
    await get_checkpointer().adelete_thread(f"{user_id}:{session_id}")
