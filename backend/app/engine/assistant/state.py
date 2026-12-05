"""问答助手的状态定义：create_agent 输入输出 + 任务信息与收尾产物字段。"""

from typing import Annotated, NotRequired, TypedDict

from langchain.agents.middleware.types import PrivateStateAttr
from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages
from pydantic import BaseModel


class Material(BaseModel):
    """一份已落盘的复习资料：标题、文件名、相对路径与字节数。"""

    title: str
    filename: str
    rel_path: str
    size: int


class AssistantState(TypedDict):
    """问答助手各轮之间传递的状态。"""

    # 账号 ID（auth.users.id），用于多用户任务隔离
    user_id: NotRequired[str]
    # 任务 ID（thread 后缀，断点续跑用）
    task_id: str
    # 当前知识库（单库；首次发送后锁定）。kb_id 为空即「简单对话」，不检索本地资料
    kb_id: NotRequired[str | None]
    kb_name: NotRequired[str | None]
    # 知识库对应的 Milvus collection（由 Web 层从 PG 解析后传入，engine 不查业务表）
    collection_name: NotRequired[str | None]
    # 已入库文档数（0 表示空库，检索工具直接给上传提示，不去打 Milvus）
    kb_document_count: NotRequired[int]
    # 文件沙箱工作区（u{user_id}），与 task_id 组成产物目录
    workspace: NotRequired[str]
    # 用户本轮的要求（原话，渲染进尾部「本轮指令」）
    requirement: str
    # 本轮深度检索档（前端「深度检索」开关传入，per-turn 覆盖）；search_textbook 经 InjectedState 读取
    deep: NotRequired[bool]
    # 多轮对话（create_agent 依赖；add_messages 每轮追加而非覆盖）
    messages: Annotated[list[AnyMessage], add_messages]
    # 落盘清单（收尾后写回）
    materials: NotRequired[list[Material]]
    # 是否完成（收尾后置 True）
    finished: NotRequired[bool]

    # —— 会话成本预算（per-session；由 SessionBudgetMiddleware 读写，口径见 app/engine/trace/llm_usage.weighted_cost）——
    # 已折叠的会话累计加权成本（PrivateStateAttr：不许 API 输入侧写入，只随 checkpoint 持久化）
    session_cost: NotRequired[Annotated[float, PrivateStateAttr]]
    # 上次折叠时当轮 trace 读数 / 所属请求 id（trace 计数器请求级，跨请求按 request_id 重新基线）
    cost_fold_mark: NotRequired[Annotated[float, PrivateStateAttr]]
    cost_fold_req: NotRequired[Annotated[str, PrivateStateAttr]]
    # 已触发成本降级（禁 deep / 停追问 / 收尾说明），会话内持续生效
    budget_exhausted: NotRequired[bool]

    # —— 会话压缩（视图层，见 assistant/compaction.py）——
    # 水位线：该 id（含）之前的消息已被一份回顾取代，不再进模型视图。**state 原文一条不删**，
    # 回显/审计照旧读得到；只裁发给模型的请求视图（与往轮检索回收同一条设计线）
    compacted_upto: NotRequired[Annotated[str, PrivateStateAttr]]
