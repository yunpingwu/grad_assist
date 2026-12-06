"""知识库表格路由：属主校验、路径校验与 JSON 返回。"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.web.api.ingest.tables import router as tables_router
from app.web.core.dependencies import get_current_user_id, get_knowledge_service
from app.web.exceptions.handlers import register_exception_handlers
from app.web.services.ingest import KnowledgeService
from app.web.services.ingest import knowledge as knowledge_service_module
from tests.web.fakes import FakeIngestionTaskRepository, FakeKnowledgeRepository

KB_ID = "kb_test"
DOC_ID = "0123456789abcdef"
TABLE_ID = "tbl_abcdef0123456789"
URL = f"/kb-tables/{KB_ID}/{DOC_ID}/{TABLE_ID}"


@pytest.fixture()
def context(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, dict, list[str]]]:
    repository = FakeKnowledgeRepository()
    current_user = {"id": 1}
    opened: list[str] = []

    monkeypatch.setattr(
        knowledge_service_module.table_assets,
        "load_table",
        lambda object_key: opened.append(object_key)
        or {"table_id": TABLE_ID, "text": "【表: 表1】\n| a |"},
    )

    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(tables_router)
    app.dependency_overrides[get_current_user_id] = lambda: current_user["id"]
    app.dependency_overrides[get_knowledge_service] = lambda: KnowledgeService(
        repository, FakeIngestionTaskRepository()
    )

    with TestClient(app) as client:
        asyncio.run(
            repository.add_base(
                {
                    "kb_id": KB_ID,
                    "owner_id": 1,
                    "name": "测试库",
                    "description": "",
                    "collection_name": "kb_phys",
                }
            )
        )
        yield client, current_user, opened


def test_get_table_returns_json(context) -> None:
    client, _, opened = context

    response = client.get(URL)

    assert response.status_code == 200, response.text
    assert response.json()["table_id"] == TABLE_ID
    assert response.headers["cache-control"] == "private, max-age=3600"
    assert opened == [f"kb/{KB_ID}/{DOC_ID}/tables/{TABLE_ID}.json"]


def test_get_table_requires_kb_owner(context) -> None:
    client, current_user, opened = context
    current_user["id"] = 2

    response = client.get(URL)

    assert response.status_code == 404
    assert opened == []


def test_get_table_rejects_bad_path(context) -> None:
    client, _, opened = context

    response = client.get(f"/kb-tables/{KB_ID}/{DOC_ID}/not-a-table")

    assert response.status_code == 404
    assert opened == []


def test_get_table_missing_returns_404(context, monkeypatch) -> None:
    client, _, _ = context

    def missing(_key: str):
        raise FileNotFoundError

    monkeypatch.setattr(knowledge_service_module.table_assets, "load_table", missing)

    response = client.get(URL)

    assert response.status_code == 404
    assert response.json()["code"] == "knowledge_table_not_found"
