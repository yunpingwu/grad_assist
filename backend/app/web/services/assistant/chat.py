"""统一助手的对话编排：中断判定、SSE 帧与请求级 metrics。

图执行与领域事件在 ``app.engine.assistant.events``；本模块只做会话/线程、HITL 续跑判断、
SSE 编码与请求收尾。
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from app.engine.assistant.constants import CANCEL_MARKER
from app.engine.assistant.events import stream_assistant as _stream_assistant_events
from app.engine.assistant.prompts import load_assistant_prompt
from app.engine.assistant.state import AssistantState
from app.engine.core import logger
from app.engine.core.safety import detect_prompt_leak
from app.engine.trace import end_request, flush_metrics, mark_stage, start_request
from app.web.services.assistant.lifecycle import get_graph
from app.web.utils.sse import format_sse


async def prepare_chat(
    *,
    user_id: int,
    session_id: str | None,
    kb: dict | None,
    query: str,
    deep: bool,
    decision: str | None = None,
    clarify_answers: list[dict] | None = None,
) -> tuple[dict | Command, dict, str]:
    """判定线程是否停在中断，生成本轮图输入与运行配置。

    知识库范围在会话首轮锁定：已有消息的线程沿用 checkpoint 里的 kb/collection，
    请求里的 kb 只在新建线程时生效。续跑用 ``Command(resume=...)`` 推进同一线程；
    停在中断却发来新问题时先自动解锁再重跑。返回 ``(assistant_input, config, session_id)``。
    """
    session_id = session_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": f"{user_id}:{session_id}"}}
    snapshot = await get_graph().aget_state(config)
    values = snapshot.values or {}

    # 已有消息的会话不允许换库：沿用首次选择；新会话才采用请求里的 kb
    if values.get("messages"):
        kb_id = values.get("kb_id")
        kb_name = values.get("kb_name")
        collection_name = values.get("collection_name")
        # 范围锁定但名称/文档数可能变化：请求里带同一个 kb 时刷新展示与计数
        if kb and kb["kb_id"] == kb_id:
            kb_name = kb["name"] or kb_name
            collection_name = kb["collection_name"] or collection_name
            kb_document_count = kb["document_count"]
        else:
            kb_document_count = values.get("kb_document_count") or 0
        workspace = values.get("workspace") or f"u{user_id}"
    else:
        kb_id = kb["kb_id"] if kb else None
        kb_name = kb["name"] if kb else None
        collection_name = kb["collection_name"] if kb else None
        kb_document_count = kb["document_count"] if kb else 0
        workspace = f"u{user_id}"

    state: AssistantState = {
        "user_id": str(user_id),
        "task_id": session_id,
        "kb_id": kb_id,
        "kb_name": kb_name,
        "collection_name": collection_name,
        "kb_document_count": kb_document_count,
        "workspace": workspace,
        "requirement": query,
        "deep": deep,
        "messages": [HumanMessage(content=query)],
    }

    # 判断线程是否停在中断（写盘确认 或 澄清反问）
    pending_interrupt = bool(getattr(snapshot, "next", None)) and any(
        task for task in getattr(snapshot, "tasks", ()) if getattr(task, "interrupts", ())
    )
    assistant_input: dict | Command = state
    if pending_interrupt:
        # 取首个挂起中断的值（用其 type 区分写盘确认与澄清反问）
        interrupt_value: dict | None = None
        for task in getattr(snapshot, "tasks", ()):
            for intr in getattr(task, "interrupts", ()):
                value = getattr(intr, "value", None)
                if isinstance(value, dict):
                    interrupt_value = value
                    break
            if interrupt_value is not None:
                break
        pending_count = _hanging_write_count(snapshot)
        if interrupt_value and interrupt_value.get("type") == "clarify":
            if clarify_answers is not None:
                # 用户回应上轮澄清反问：按问题逐一作答，续跑同一线程
                assistant_input = Command(resume={"answers": clarify_answers})
            else:
                # 停在澄清却发来新问题 → 自动取消本轮澄清（返回空答案解锁线程），再正常跑新问题
                logger.info(f"session {session_id} 停在澄清反问但收到新问题，自动取消本轮澄清")
                await get_graph().ainvoke(Command(resume={CANCEL_MARKER: True}), config)
                assistant_input = state
        elif decision in ("approve", "reject"):
            # 用户回应上轮确认：对该中断里全部挂起的写盘调用统一生效，续跑同一线程
            assistant_input = Command(resume={"decisions": [{"type": decision}] * pending_count})
        else:
            # 方案A：停在写盘确认却发来新问题 → 自动拒绝本次写盘（解锁线程），再正常跑新问题
            logger.info(f"session {session_id} 停在写盘确认但收到新问题，自动拒绝本次写盘")
            await get_graph().ainvoke(
                Command(resume={"decisions": [{"type": "reject"}] * pending_count}), config
            )
            assistant_input = state

    return assistant_input, config, session_id


async def chat_events(assistant_input: dict | Command, config: dict, session_id: str, query: str) -> AsyncIterator[str]:
    """把一轮对话编码成 SSE 帧，并负责请求级 metrics 的收尾。"""
    metrics = start_request(session_id, query)
    t_start = time.perf_counter()
    try:
        async for ev in stream_assistant(assistant_input, config, session_id):
            yield format_sse(ev)
    except ValueError as exc:
        # 知识库未登记等业务错误
        metrics.error_type = type(exc).__name__
        yield format_sse({"type": "error", "message": str(exc)})
    except Exception as exc:
        metrics.error_type = type(exc).__name__
        logger.exception(f"统一对话执行失败: {exc}")
        yield format_sse({"type": "error", "message": "回答生成失败"})
    finally:
        # 总耗时 = 请求进入到最后一条事件（含收尾落盘前），随后聚合落库
        mark_stage("total_ms", (time.perf_counter() - t_start) * 1000)
        # 输出侧留痕（不拦截：流式已把 token 发给前端，事后无法撤回）：
        # 答案疑似复述系统提示词或漏出配置形态时告警并落进 metrics 记录
        if detect_prompt_leak(metrics.answer_content, load_assistant_prompt("system")):
            metrics.output_leak_suspected = True
            logger.warning(f"回答疑似泄露系统提示词/敏感形态（session {session_id}）")
        flush_metrics()
        end_request()


async def stream_assistant(
    assistant_input: dict | Command, config: dict, session_id: str
) -> AsyncIterator[dict]:
    """兼容旧调用：注入当前图，领域事件由 ``app.engine.assistant.events`` 产出。"""
    async for event in _stream_assistant_events(get_graph(), assistant_input, config, session_id):
        yield event


def _hanging_write_count(snapshot: Any) -> int:
    """挂起的写盘调用数 = 各中断 payload 的 ``action_requests`` 总和（无快照时兜底 1）。

    HITL 把一轮所有待确认调用打包进同一个 interrupt；resume 的 decisions 数必须与之一致。
    """
    count = 0
    for task in getattr(snapshot, "tasks", ()):
        for intr in getattr(task, "interrupts", ()):
            value = getattr(intr, "value", None)
            if isinstance(value, dict):
                count += len(value.get("action_requests") or ())
    return max(count, 1)
