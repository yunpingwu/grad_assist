"""助手事件流：消费图执行，产出领域事件。

这里只产出 ``thought`` / ``token`` / ``tool`` / ``ask_confirm`` / ``ask_clarify`` / ``done``
这类领域事件，不拼 ``data: ...`` 帧，也不 import FastAPI。图由调用方注入（而不是读全局
单例），这样 web 层可以换假图做单测，助手也不需要知道 checkpointer 的装配方式。
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

from langgraph.types import Command

from app.engine.core import logger
from app.engine.core.safety import strip_boundary
from app.engine.trace import get_metrics, mark_stage


async def stream_assistant(
    graph: Any,
    assistant_input: dict | Command,
    config: dict,
    session_id: str,
) -> AsyncIterator[dict]:
    """以领域事件流消费助手的一轮执行（新会话与断点续跑共用）。

    ``graph`` 由 web 层的 lifecycle 注入；本函数不持有图单例。
    """
    t0 = time.perf_counter()
    first_token = False
    first_event = False

    def mark_first_event() -> None:
        """首个用户可见事件（thought / tool / token 任一）的延迟：前端真开始出现字的时刻。"""
        nonlocal first_event
        if not first_event:
            mark_stage("llm_first_event_ms", (time.perf_counter() - t0) * 1000)
            first_event = True

    async for chunk, meta in graph.astream(
        assistant_input, config=config, stream_mode="messages", durability="sync"
    ):
        node = (meta or {}).get("langgraph_node")
        if node == "model":
            # 工具调用回合：模型先"说"的一段（如「已定位到相关章节…我再取回代码」）放在 content，
            real_calls = [tc for tc in (getattr(chunk, "tool_call_chunks", None) or []) if tc.get("name")]
            speech = getattr(chunk, "content", "") or ""
            reasoning = getattr(chunk, "reasoning_content", None)
            if not reasoning:
                reasoning = (getattr(chunk, "additional_kwargs", {}) or {}).get("reasoning_content")
            if real_calls:
                seg = (str(reasoning) if reasoning else "") + ("\n" if reasoning and speech else "") + speech
                if seg.strip():
                    mark_first_event()
                    yield {"type": "thought", "content": seg.strip()}
                continue
            # 纯正文回合：推理 → thought；正文 → 最终回答 token
            if reasoning:
                mark_first_event()
                yield {"type": "thought", "content": str(reasoning)}
            if speech:
                mark_first_event()
                if not first_token:
                    # 首个回答正文 token 距开始执行的延迟（首 token 延迟）
                    mark_stage("llm_first_token_ms", (time.perf_counter() - t0) * 1000)
                    first_token = True
                metrics = get_metrics()
                if metrics is not None:
                    metrics.answer_content += str(speech)
                yield {"type": "token", "content": speech}
        elif node == "tools":
            # 工具结果：前端展示。展示走 artifact 的干净原文 / 剥掉边界标记（与 /history 回显同一策略）：
            # 模型侧 content 已包外部资料边界、带随机串，不该漏给用户看（见 app/engine/core/safety.py）
            tm_name = getattr(chunk, "name", None)
            if tm_name:
                mark_first_event()
                artifact = getattr(chunk, "artifact", None) or {}
                display = artifact.get("content") or strip_boundary(getattr(chunk, "content", "") or "")
                yield {"type": "tool", "status": "done", "name": tm_name, "content": display}

    # 回答生成结束（含工具调用与最终回答），记录生成阶段总耗时
    mark_stage("llm_total_ms", (time.perf_counter() - t0) * 1000)

    # 检测是否停留在中断（HumanInTheLoop 写盘确认 / 澄清反问），按类型分发事件
    snapshot = await graph.aget_state(config)
    # 调试：多轮交互消息的全量结构仅输出到控制台（不推送前端、不落盘）
    logger.info(
        f"消息结构(session {session_id}): "
        f"{json.dumps(_dump_messages((snapshot.values or {}).get('messages', [])), ensure_ascii=False)}"
    )
    # 停在中断（next 非空且 tasks 带 interrupts）→ 等确认/作答；否则正常收尾
    pending_interrupt = bool(getattr(snapshot, "next", None)) and any(
        task for task in getattr(snapshot, "tasks", ()) if getattr(task, "interrupts", ())
    )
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
        if interrupt_value and interrupt_value.get("type") == "clarify":
            # 澄清反问：把问题（及校验失败提示）原样抛给前端
            yield {
                "type": "ask_clarify",
                "session_id": session_id,
                "questions": interrupt_value.get("questions") or [],
                "max_questions": interrupt_value.get("max_questions", 3),
                "error": interrupt_value.get("error") or "",
            }
        else:
            yield {
                "type": "ask_confirm",
                "session_id": session_id,
                "message": "助手准备写入文件以生成学习资料，是否允许？",
            }
    else:
        metrics = get_metrics()
        done_event = {"type": "done", "session_id": session_id}
        if metrics is not None:
            # 附带观测字段便于评测脚本与客户端直接关联回答和检索证据；
            # 同一份数据随后仍会由 flush_metrics 写入 metrics.log。
            done_event.update(
                {
                    "request_id": metrics.request_id,
                    "retrieved_chunk_ids": list(metrics.retrieved_chunk_ids),
                    "answer_content": metrics.answer_content,
                }
            )
        yield done_event


def _dump_messages(messages: list) -> list[dict]:
    """把线程消息抽成可读结构（type/content/tool_calls 等），供调试查看。"""
    out: list[dict] = []
    for m in messages:
        item: dict = {"type": m.type, "content": str(m.content)}
        reasoning = getattr(m, "reasoning_content", None)
        if not reasoning:
            reasoning = (getattr(m, "additional_kwargs", {}) or {}).get("reasoning_content")
        if reasoning:
            item["reasoning_content"] = str(reasoning)
        tool_calls = getattr(m, "tool_calls", None)
        if tool_calls:
            item["tool_calls"] = [
                {"name": tc.get("name"), "args": tc.get("args"), "id": tc.get("id")} for tc in tool_calls
            ]
        tool_call_id = getattr(m, "tool_call_id", None)
        if tool_call_id:
            item["tool_call_id"] = tool_call_id
        name = getattr(m, "name", None)
        if name:
            item["name"] = name
        out.append(item)
    return out
