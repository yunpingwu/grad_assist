"""问答助手图：create_agent 单层 ReAct，middleware 承担上下文治理与护栏。

装配顺序见 ``build_graph`` 的 middleware 列表。动态提示词只装全局静态壳，本轮指令由
``record_turn_instruction`` 在轮首追加到历史之后，以保住前缀缓存。
"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ModelRequest,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
    before_agent,
    dynamic_prompt,
)
from langchain_core.messages import SystemMessage
from langchain_core.prompts import PromptTemplate
from langgraph.runtime import Runtime

from app.engine.assistant.compaction import HistoryCompactionMiddleware
from app.engine.assistant.middleware import SessionBudgetMiddleware
from app.engine.assistant.prompts import load_assistant_prompt
from app.engine.assistant.state import AssistantState
from app.engine.assistant.tool_history import demote_used_tool_results
from app.engine.assistant.tools import ASSISTANT_TOOLS
from app.engine.config import budget_config
from app.engine.core.message_sources import TURN_INSTRUCTION_SOURCE
from app.engine.infra.llm import get_llm_client


@dynamic_prompt
def assistant_system_prompt(request: ModelRequest) -> str:
    """渲染 system prompt 正文：只留全局静态壳，本轮变动的一律不进。

    前缀缓存按「从第一条 token 起完全相同」匹配，知识库名/任务目标换个会话或换轮就变，
    留在壳里就把其后的整段历史划出公共前缀；它们改由 ``record_turn_instruction`` 落到历史之后。
    """
    return load_assistant_prompt("system")


def _render_turn_instruction(state: dict) -> str:
    """渲染「本轮指令」正文：当前知识库（或简单对话）+ 用户本轮目标。

    只有每轮会变的内容才放这里；稳定规则一律留在静态壳，否则每次换轮都会切断历史前缀。
    """
    kb_name = state.get("kb_name")
    scope = (
        f"当前知识库：《{kb_name}》。"
        if kb_name
        else "当前未选择知识库（简单对话，不检索本地资料）。"
    )
    requirement = state.get("requirement") or "回答用户当前问题。"
    return PromptTemplate.from_template(load_assistant_prompt("turn")).format(
        scope=scope,
        requirement=requirement,
    )


@before_agent(state_schema=AssistantState)
async def record_turn_instruction(state: AssistantState, runtime: Runtime) -> dict:
    """把本轮指令作为尾部 SystemMessage 落进 state，一轮只落一次。

    放尾部而非 system prompt，避免每轮变动的内容切断历史前缀；内容一致时不重复追加。
    """
    content = _render_turn_instruction(state)
    messages = state.get("messages") or []
    if messages:
        last = messages[-1]
        if (
            last.type == "system"
            and (last.additional_kwargs or {}).get("lc_source") == TURN_INSTRUCTION_SOURCE
            and str(last.content) == content
        ):
            return {}
    return {
        "messages": [
            SystemMessage(content=content, additional_kwargs={"lc_source": TURN_INSTRUCTION_SOURCE})
        ]
    }


def build_graph(checkpointer=None):
    """构建问答助手（create_agent 单层 ReAct），返回编译后的图。"""
    # 护栏：会话成本预算（BUDGET_ENABLED=false 时整体不装）。必须排在列表最后：
    # after_model 逆注册序执行，最后注册的先跑——被 HITL interrupt 掐断的调用也能先折叠成本
    budget_guard = [SessionBudgetMiddleware()] if budget_config.enabled else []
    return create_agent(
        model=get_llm_client(enable_thinking=False),
        tools=list(ASSISTANT_TOOLS),  # 工具清单唯一来源（assistant/tools/__init__.py），避免两处各自漂移
        middleware=[
            # before_agent：轮首压缩（超窗口半数才压；只裁模型视图，state 原文不删）。
            # 必须排在 record_turn_instruction 之前：压完再追加本轮指令，指令永远不会被折进回顾
            HistoryCompactionMiddleware(),
            record_turn_instruction,  # before_agent：本轮指令落 state 一次
            demote_used_tool_results,  # before_agent：往轮检索原文回收成一句占位，写回 state
            assistant_system_prompt,  # dynamic_prompt：只渲染全局静态壳（本轮变量不进壳）
            ModelCallLimitMiddleware(run_limit=20),  # 护栏：步数上限（到顶 end 收尾）
            # 护栏：检索是最贵也最不稳的两个工具，按轮封顶——超额的调用在模型侧就被拦下
            ToolCallLimitMiddleware(tool_name="search_textbook", run_limit=4),
            ToolCallLimitMiddleware(tool_name="search_web", run_limit=2),
            # 护栏：工具抛异常 → 先原地重试一次，耗尽后回官方说明文本（模型据此改参数或收尾）
            ToolRetryMiddleware(max_retries=1, on_failure="continue"),
            HumanInTheLoopMiddleware(
                interrupt_on={"write_file": True, "edit_file": True, "append_file": True}
            ),  # 护栏：所有写盘动作写前人工确认
            *budget_guard,  # 护栏：per-session 成本上限（装配位置理由见 assistant/middleware.py）
        ],
        state_schema=AssistantState,  # 需含 messages(add_messages)
        checkpointer=checkpointer,
    )
