"""助手图装配测试：静态壳与尾部本轮指令的排布、压缩顺序与工具清单。

意图识别已下线：这里钉住「不再有前置理解节点」，以及静态壳只装全局内容、
每轮变量一律走尾部 SystemMessage 这两条前缀缓存纪律。
"""

import asyncio
import dataclasses

from langchain.agents.middleware import SummarizationMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.engine.assistant import graph
from app.engine.assistant.compaction import HistoryCompactionMiddleware


def _middleware_chain(monkeypatch) -> list:
    """从 build_graph 抓生产装配的中间件链（只桩 create_agent）。"""
    captured: dict = {}
    monkeypatch.setattr(graph, "create_agent", lambda **kw: captured.update(kw) or "stub_graph")
    assert graph.build_graph() == "stub_graph"
    return captured["middleware"]


def test_compaction_replaces_summarization_middleware(monkeypatch) -> None:
    """压缩用自研件而非官方 SummarizationMiddleware，且必须排在本轮指令之前。

    官方件挂在 ``before_model``（每次模型调用都判）且用 RemoveMessage 整段替换 state：
    触发可能落在一轮中间，本轮指令会被折进回顾；回显读的就是 state，用户刷新后对话直接塌掉。
    自研件挂 ``before_agent``：压完才追加本轮指令（顺序反了就会互相吃），且只裁模型视图。
    """
    chain = _middleware_chain(monkeypatch)

    assert not any(isinstance(m, SummarizationMiddleware) for m in chain), "自研压缩上线后不该再装官方摘要中间件"
    compaction = next(m for m in chain if isinstance(m, HistoryCompactionMiddleware))
    assert chain.index(compaction) < chain.index(graph.record_turn_instruction), (
        "压缩必须在「本轮指令」之前：反了的话本轮指令会落进被压区域，模型当轮就看不到知识库名与任务目标"
    )


def test_intent_node_is_gone(monkeypatch) -> None:
    """前置意图识别已下线：图里不再有理解节点，也不再依赖意图行为块。"""
    chain = _middleware_chain(monkeypatch)
    assert not hasattr(graph, "understand_query"), "意图识别节点应已删除"
    assert not hasattr(graph, "detect_intent"), "图模块不该再 import 意图识别"
    assert not any(type(m).__name__.startswith("Intent") for m in chain), "中间件链里不应再出现意图相关件"


def test_no_turn_tool_budget_guard(monkeypatch) -> None:
    """轮内工具结果不设体积闸门：大任务（整章整理、多教材交叉）需要成批取材料，
    硬闸门会把它拦在半路——窗口放大后轮内膨胀本就装得下（见 compaction.py 的触发线）。"""
    chain = _middleware_chain(monkeypatch)
    assert not any("TurnToolBudget" in type(m).__name__ for m in chain), "轮内体积闸门已被要求移除"


def _render_system_prompt(state: dict) -> str:
    """走 dynamic_prompt 中间件渲染一次 system prompt，返回注入后的文本。"""
    kwargs = {f.name: None for f in dataclasses.fields(ModelRequest)}
    kwargs.update(messages=[], state=state)
    request = ModelRequest(**kwargs)
    captured: dict[str, str] = {}

    async def _handler(req: ModelRequest) -> ModelResponse:
        captured["prompt"] = req.system_prompt
        return ModelResponse(result=[])

    asyncio.run(graph.assistant_system_prompt.awrap_model_call(request, _handler))
    return captured["prompt"]


def test_system_prompt_is_turn_invariant() -> None:
    """system prompt 只留全局静态壳：换知识库、换问句，渲染结果必须逐字相同。

    前缀缓存按「从第一条 token 起完全相同」匹配，壳里只要还有一个每轮变的字段，
    它后面的整段历史就被划出公共前缀（2026-10-06 探针实见：跨轮命中钉死 3072，
    t3 的 9.7k token 历史 0 复用）。本轮变动改由 ``record_turn_instruction`` 放尾部。
    """
    states = [
        {"requirement": "什么是指针?", "kb_name": "T1"},
        {"requirement": "再来十道题", "kb_name": "C语言程序设计"},
        {"requirement": "帮我整理成笔记", "kb_name": "数据结构"},
    ]
    rendered = [_render_system_prompt(s) for s in states]
    assert all(r == rendered[0] for r in rendered), "system prompt 随本轮 state 变了，跨轮前缀必丢"
    assert "{" not in rendered[0], "模板占位符没被替换干净"
    for state in states:
        assert state["requirement"] not in rendered[0], "任务目标漏进静态壳"
        assert state["kb_name"] not in rendered[0], "知识库名漏进静态壳"


def test_turn_instruction_renders_knowledge_base_and_goal() -> None:
    """本轮指令只装每轮变动的内容：当前知识库与用户原话。"""
    content = graph._render_turn_instruction(
        {"requirement": "解释一下快速排序的划分过程", "kb_name": "数据结构"}
    )
    assert "当前知识库：《数据结构》" in content
    assert "解释一下快速排序的划分过程" in content
    assert "意图" not in content, "意图识别已下线，指令里不该再出现意图预判"


def test_turn_instruction_falls_back_when_requirement_empty() -> None:
    """requirement 缺失时也要渲染出可执行的兜底目标，不留空段。"""
    content = graph._render_turn_instruction({"kb_name": "T"})
    assert "回答用户当前问题" in content and "《T》" in content


def test_turn_instruction_marks_simple_chat_without_kb() -> None:
    """未选知识库时明确告知模型走简单对话，不检索本地资料。"""
    content = graph._render_turn_instruction({"requirement": "你好"})
    assert "未选择知识库" in content and "简单对话" in content


def test_turn_instruction_recorded_into_state_once() -> None:
    """本轮指令在轮首落进 state 一次：之后各次调用都沿用同一条，位置不再漂移。

    旧写法是每次模型调用往尾部重贴，于是第 2 次起消息变成 ``[历史, AI1, tool1, 指令]``，
    与第 1 次存下的 ``[历史, 指令]`` 前缀当场分叉（planA64k 实见 t1 later=[3072, 14336]，
    指令进壳时是 [3584, 8960, 18432] 单调上行）。
    """
    state = {
        "requirement": "本轮问题",
        "kb_name": "T",
        "messages": [HumanMessage(content="上一轮问题"), AIMessage(content="上一轮回答"), HumanMessage(content="本轮问题")],
    }
    update = asyncio.run(graph.record_turn_instruction.abefore_agent(state, None))
    added = update["messages"]
    assert len(added) == 1 and isinstance(added[0], SystemMessage), added
    content = added[0].content
    assert "## 任务目标" in content and "本轮问题" in content
    assert "当前知识库：《T》" in content
    assert added[0].additional_kwargs.get("lc_source") == "turn_instruction", "需可识别，供过滤与去重"


def test_turn_instruction_not_appended_twice_in_one_turn() -> None:
    """同一轮重入（resume 回同一线程）不重复追加：内容一致即视为已落定。"""
    state = {
        "requirement": "本轮问题",
        "kb_name": "T",
        "messages": [HumanMessage(content="本轮问题")],
    }
    first = asyncio.run(graph.record_turn_instruction.abefore_agent(state, None))["messages"][0]
    reentry = {**state, "messages": [*state["messages"], first]}
    assert asyncio.run(graph.record_turn_instruction.abefore_agent(reentry, None)) in (None, {})


def test_turn_instruction_hook_is_before_agent_not_wrap_model_call(monkeypatch) -> None:
    """指令与历史降级都走 ``@before_agent``（一轮一次），不能再挂 ``wrap_model_call``（每调用一次）。

    每调用重贴/每调用重算视图，就是轮内前缀分叉与字节翻转的成因。
    """
    captured: dict = {}
    monkeypatch.setattr(graph, "create_agent", lambda **kw: captured.update(kw) or "stub_graph")
    graph.build_graph()
    chain = captured["middleware"]
    assert not hasattr(graph, "append_turn_instruction"), "尾部重贴的旧挂点应已删除"
    assert graph.record_turn_instruction in chain and graph.demote_used_tool_results in chain


def test_read_chunk_is_retired(monkeypatch) -> None:
    """重取工具下线：历史里连片段 id 都不留了，留着它只会让模型去调一个无从下手的工具。"""
    captured: dict = {}
    monkeypatch.setattr(graph, "create_agent", lambda **kw: captured.update(kw) or "stub_graph")
    graph.build_graph()
    names = [getattr(t, "name", None) for t in captured["tools"]]
    assert "read_chunk" not in names, names
    assert "search_textbook" in names
