"""对话知识库范围：首轮采用请求 kb，已有会话锁定首次范围，不选库即简单对话。"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from langchain_core.messages import HumanMessage

from app.web.services.assistant import chat as chat_service


class _Graph:
    """只回答 aget_state：新会话空 state，旧会话带消息与已锁定范围。"""

    def __init__(self, values: dict) -> None:
        self.values = values

    async def aget_state(self, _config: dict) -> SimpleNamespace:
        return SimpleNamespace(values=self.values, next=None, tasks=(), created_at=None)


def _prepare(monkeypatch, values: dict, kb: dict | None):
    monkeypatch.setattr(chat_service, "get_graph", lambda: _Graph(values))
    return asyncio.run(
        chat_service.prepare_chat(
            user_id=7,
            session_id="s1",
            kb=kb,
            query="问题",
            deep=False,
        )
    )


def test_new_session_uses_request_kb(monkeypatch) -> None:
    kb = {"kb_id": "kb_1", "name": "库A", "collection_name": "kb_coll", "document_count": 3}

    state, config, session_id = _prepare(monkeypatch, {}, kb)

    assert config["configurable"]["thread_id"] == "7:s1"
    assert session_id == "s1"
    assert (state["kb_id"], state["kb_name"], state["collection_name"]) == ("kb_1", "库A", "kb_coll")
    assert state["kb_document_count"] == 3
    assert state["workspace"] == "u7"
    assert state["user_id"] == "7"


def test_new_session_without_kb_is_simple_chat(monkeypatch) -> None:
    state, _, _ = _prepare(monkeypatch, {}, None)

    assert state["kb_id"] is None and state["collection_name"] is None
    assert state["kb_document_count"] == 0
    assert state["workspace"] == "u7"


def test_existing_session_locks_scope_and_refreshes_count(monkeypatch) -> None:
    """已有消息的线程不因请求换库；请求带同一 kb 时只刷新文档数。"""
    values = {
        "messages": [HumanMessage(content="上一轮")],
        "kb_id": "kb_old",
        "kb_name": "旧库",
        "collection_name": "old_coll",
        "kb_document_count": 1,
        "workspace": "u7",
    }
    requested = {"kb_id": "kb_old", "name": "旧库", "collection_name": "old_coll", "document_count": 5}

    state, _, _ = _prepare(monkeypatch, values, requested)

    assert (state["kb_id"], state["kb_name"], state["collection_name"]) == ("kb_old", "旧库", "old_coll")
    assert state["kb_document_count"] == 5, "同库请求应刷新文档数，空库上传后无需新开会话"


def test_existing_session_ignores_different_request_kb(monkeypatch) -> None:
    values = {
        "messages": [HumanMessage(content="上一轮")],
        "kb_id": "kb_old",
        "kb_name": "旧库",
        "collection_name": "old_coll",
        "kb_document_count": 1,
        "workspace": "u7",
    }
    requested = {"kb_id": "kb_new", "name": "新库", "collection_name": "new_coll", "document_count": 9}

    state, _, _ = _prepare(monkeypatch, values, requested)

    assert state["kb_id"] == "kb_old" and state["collection_name"] == "old_coll"
    assert state["kb_document_count"] == 1
