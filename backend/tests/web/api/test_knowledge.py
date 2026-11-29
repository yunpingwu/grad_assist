"""知识库路由：CRUD、属主隔离与 document_count。真实 KnowledgeService + 内存仓储。"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.web.api.ingest.knowledge import router as knowledge_router
from app.web.core.dependencies import get_current_user_id, get_knowledge_service, verify_csrf
from app.web.exceptions.handlers import register_exception_handlers
from app.web.services.ingest import KnowledgeService
from app.web.services.ingest import knowledge as knowledge_service_module
from tests.web.fakes import FakeKnowledgeRepository


@pytest.fixture()
def context(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, FakeKnowledgeRepository, dict]]:
    repository = FakeKnowledgeRepository()
    current_user = {"id": 1}
    calls: list[tuple] = []

    monkeypatch.setattr(
        knowledge_service_module.milvus_client, "drop_collection", lambda name: calls.append(("drop", name))
    )
    monkeypatch.setattr(
        knowledge_service_module,
        "remove_kb_files",
        lambda owner_id, kb_id: calls.append(("rm", owner_id, kb_id)),
    )
    monkeypatch.setattr(
        knowledge_service_module.asset_cleanup,
        "delete_kb_assets",
        lambda kb_id: calls.append(("rm-assets", kb_id)),
    )

    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(knowledge_router)
    app.dependency_overrides[get_current_user_id] = lambda: current_user["id"]
    app.dependency_overrides[get_knowledge_service] = lambda: KnowledgeService(repository)
    app.dependency_overrides[verify_csrf] = lambda: None
    app.state.milvus_calls = calls

    with TestClient(app) as client:
        yield client, repository, current_user


def _create(client: TestClient, name: str = "课程资料", description: str = "研究生课程") -> dict:
    resp = client.post("/knowledge-bases", json={"name": name, "description": description})
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_create_list_get_update_delete(context) -> None:
    client, repository, _ = context

    created = _create(client)
    assert created["name"] == "课程资料"
    assert created["description"] == "研究生课程"
    assert created["document_count"] == 0
    assert created["status"] == "active"
    assert "collection_name" not in created, "物理 collection 不暴露给客户端"

    listed = client.get("/knowledge-bases")
    assert listed.status_code == 200
    assert [item["id"] for item in listed.json()] == [created["id"]]

    detail = client.get(f"/knowledge-bases/{created['id']}")
    assert detail.status_code == 200
    assert detail.json()["name"] == "课程资料"

    updated = client.patch(
        f"/knowledge-bases/{created['id']}",
        json={"name": "改名后的库", "description": "新描述"},
    )
    assert updated.status_code == 200
    assert updated.json()["name"] == "改名后的库"
    assert updated.json()["description"] == "新描述"

    noop = client.patch(f"/knowledge-bases/{created['id']}", json={})
    assert noop.status_code == 200
    assert noop.json()["name"] == "改名后的库"

    collection = repository.bases[created["id"]].collection_name
    deleted = client.delete(f"/knowledge-bases/{created['id']}")
    assert deleted.status_code == 204
    assert client.get(f"/knowledge-bases/{created['id']}").status_code == 404
    assert repository.bases == {}
    assert ("drop", collection) in client.app.state.milvus_calls
    assert ("rm", 1, created["id"]) in client.app.state.milvus_calls
    assert ("rm-assets", created["id"]) in client.app.state.milvus_calls


def test_document_count_is_exposed(context) -> None:
    client, repository, _ = context
    created = _create(client)
    repository.bases[created["id"]].document_count = 3

    assert client.get("/knowledge-bases").json()[0]["document_count"] == 3
    assert client.get(f"/knowledge-bases/{created['id']}").json()["document_count"] == 3


def test_list_documents_exposes_names_and_chunk_counts(context) -> None:
    client, repository, current_user = context
    created = _create(client)
    asyncio.run(
        repository.sync_documents(
            created["id"],
            {"d1", "d2", "d3"},
            {"d1": "讲义.md", "d2": "课件.pdf"},
            {"d1": 3, "d2": 5},
        )
    )

    response = client.get(f"/knowledge-bases/{created['id']}/documents")

    assert response.status_code == 200, response.text
    items = {item["doc_id"]: item for item in response.json()}
    assert items["d1"]["filename"] == "讲义.md"
    assert items["d1"]["chunk_count"] == 3
    assert items["d2"]["filename"] == "课件.pdf"
    # 接入 documents 表之前入库的文档没有文件名可回溯，先给占位名
    assert items["d3"]["filename"].startswith("历史文档 d3")

    current_user["id"] = 2
    assert client.get(f"/knowledge-bases/{created['id']}/documents").status_code == 404


def test_duplicate_name_conflicts(context) -> None:
    client, _, _ = context
    _create(client, name="同名")

    duplicate = client.post("/knowledge-bases", json={"name": "同名"})
    assert duplicate.status_code == 409
    assert duplicate.json()["code"] == "knowledge_base_name_taken"

    created = _create(client, name="另一个")
    conflict = client.patch(f"/knowledge-bases/{created['id']}", json={"name": "同名"})
    assert conflict.status_code == 409


def test_knowledge_base_quota(context, monkeypatch) -> None:
    client, _, _ = context
    monkeypatch.setattr(knowledge_service_module.knowledge_config, "max_bases_per_user", 1)
    _create(client, name="第一个")

    denied = client.post("/knowledge-bases", json={"name": "第二个"})

    assert denied.status_code == 409
    assert denied.json()["code"] == "knowledge_base_quota_exceeded"


def test_blank_name_rejected(context) -> None:
    client, _, _ = context

    invalid = client.post("/knowledge-bases", json={"name": "   "})
    assert invalid.status_code == 400
    assert invalid.json()["code"] == "invalid_knowledge_base_name"


def test_owner_isolation(context) -> None:
    client, repository, current_user = context
    created = _create(client)

    current_user["id"] = 2
    assert client.get("/knowledge-bases").json() == []
    assert client.get(f"/knowledge-bases/{created['id']}").status_code == 404
    assert client.patch(f"/knowledge-bases/{created['id']}", json={"name": "x"}).status_code == 404
    assert client.delete(f"/knowledge-bases/{created['id']}").status_code == 404

    assert repository.bases[created["id"]].owner_id == 1
