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
from tests.web.fakes import FakeIngestionTaskRepository, FakeKnowledgeRepository


@pytest.fixture()
def context(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, FakeKnowledgeRepository, dict]]:
    repository = FakeKnowledgeRepository()
    tasks = FakeIngestionTaskRepository()
    current_user = {"id": 1}
    calls: list[tuple] = []

    monkeypatch.setattr(
        knowledge_service_module.milvus_client, "drop_collection", lambda name: calls.append(("drop", name))
    )
    monkeypatch.setattr(
        knowledge_service_module.milvus_client,
        "delete_by_field",
        lambda name, field, value: calls.append(("delete-field", name, field, value)),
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
    monkeypatch.setattr(
        knowledge_service_module.asset_cleanup,
        "delete_doc_assets",
        lambda kb_id, doc_id: calls.append(("rm-doc-assets", kb_id, doc_id)),
    )

    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(knowledge_router)
    app.dependency_overrides[get_current_user_id] = lambda: current_user["id"]
    app.dependency_overrides[get_knowledge_service] = lambda: KnowledgeService(repository, tasks)
    app.dependency_overrides[verify_csrf] = lambda: None
    app.state.milvus_calls = calls
    app.state.ingestion_tasks = tasks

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
    assert [item["id"] for item in listed.json()["items"]] == [created["id"]]
    assert listed.json()["total"] == 1
    assert listed.json()["page_size"] == 8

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

    listed = client.get("/knowledge-bases").json()
    assert listed["items"][0]["document_count"] == 3
    assert listed["total_documents"] == 3, "概览的文档数应是全部 KB 合计，不受分页影响"
    assert client.get(f"/knowledge-bases/{created['id']}").json()["document_count"] == 3


def test_list_bases_paginates_and_searches(context) -> None:
    client, repository, _ = context
    created = [
        _create(
            client,
            name=f"课程库 {index:02d}",
            description="研究生课程" if index % 2 == 0 else "本科课程",
        )
        for index in range(9)
    ]
    repository.bases[created[0]["id"]].document_count = 2

    first = client.get("/knowledge-bases")
    second = client.get("/knowledge-bases", params={"page": 2})

    assert first.status_code == 200, first.text
    assert first.json()["page_size"] == 8, "知识库列表默认每页 8 个"
    assert len(first.json()["items"]) == 8
    assert second.json()["total"] == 9
    assert len(second.json()["items"]) == 1
    first_ids = {item["id"] for item in first.json()["items"]}
    second_ids = {item["id"] for item in second.json()["items"]}
    assert first_ids.isdisjoint(second_ids), "分页之间不应有重复"

    # 越界页码夹回最后一页，避免删除后前端停在空列表
    far = client.get("/knowledge-bases", params={"page": 9})
    assert far.json()["page"] == 2
    assert len(far.json()["items"]) == 1

    searched = client.get("/knowledge-bases", params={"q": "本科"})
    assert searched.json()["total"] == 4
    assert all("本科" in item["description"] for item in searched.json()["items"])
    assert searched.json()["total_documents"] == 2, "概览文档数不随搜索过滤"

    by_name = client.get("/knowledge-bases", params={"q": "课程库 03"})
    assert by_name.json()["total"] == 1
    assert by_name.json()["items"][0]["name"] == "课程库 03"

    empty = client.get("/knowledge-bases", params={"q": "不存在", "page": 5})
    assert empty.json()["total"] == 0
    assert empty.json()["items"] == []
    assert empty.json()["page"] == 1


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
    body = response.json()
    assert body["total"] == 3
    assert body["page"] == 1
    assert body["page_size"] == 10
    items = {item["doc_id"]: item for item in body["items"]}
    assert items["d1"]["filename"] == "讲义.md"
    assert items["d1"]["chunk_count"] == 3
    assert items["d2"]["filename"] == "课件.pdf"
    # 接入 documents 表之前入库的文档没有文件名可回溯，先给占位名
    assert items["d3"]["filename"].startswith("历史文档 d3")

    current_user["id"] = 2
    assert client.get(f"/knowledge-bases/{created['id']}/documents").status_code == 404


def test_list_documents_paginates(context) -> None:
    client, repository, _ = context
    created = _create(client)
    asyncio.run(
        repository.sync_documents(
            created["id"],
            {f"d{index:02d}" for index in range(12)},
            {f"d{index:02d}": f"资料 {index:02d}.md" for index in range(12)},
            {},
        )
    )

    first = client.get(f"/knowledge-bases/{created['id']}/documents", params={"page": 1, "page_size": 10})
    second = client.get(f"/knowledge-bases/{created['id']}/documents", params={"page": 2, "page_size": 10})

    assert first.status_code == 200, first.text
    assert len(first.json()["items"]) == 10
    assert second.json()["items"], "第二页应返回剩余文档"
    assert len(second.json()["items"]) == 2
    assert second.json()["total"] == 12
    first_ids = {item["doc_id"] for item in first.json()["items"]}
    second_ids = {item["doc_id"] for item in second.json()["items"]}
    assert first_ids.isdisjoint(second_ids), "分页之间不应有重复"

    # 越界页码夹回最后一页，避免删除文档后前端停在空列表
    far = client.get(f"/knowledge-bases/{created['id']}/documents", params={"page": 9, "page_size": 10})
    assert far.json()["page"] == 2
    assert len(far.json()["items"]) == 2


def test_delete_document_removes_vectors_metadata_and_assets(context) -> None:
    client, repository, _ = context
    created = _create(client)
    asyncio.run(
        repository.sync_documents(
            created["id"],
            {"d1", "d2"},
            {"d1": "讲义.md", "d2": "课件.pdf"},
            {"d1": 3, "d2": 5},
        )
    )
    repository.bases[created["id"]].document_count = 2
    collection = repository.bases[created["id"]].collection_name

    response = client.delete(f"/knowledge-bases/{created['id']}/documents/d1")

    assert response.status_code == 204, response.text
    assert "d1" not in repository.documents
    assert "d2" in repository.documents
    assert repository.bases[created["id"]].document_count == 1
    assert ("delete-field", collection, "doc_id", "d1") in client.app.state.milvus_calls
    assert ("rm-doc-assets", created["id"], "d1") in client.app.state.milvus_calls

    # DELETE 幂等：重复删除不报错，计数不继续下降
    again = client.delete(f"/knowledge-bases/{created['id']}/documents/d1")
    assert again.status_code == 204
    assert repository.bases[created["id"]].document_count == 1


def test_delete_document_rejects_running_ingestion(context) -> None:
    client, repository, _ = context
    created = _create(client)
    asyncio.run(repository.sync_documents(created["id"], {"d1"}, {"d1": "讲义.md"}, {"d1": 3}))
    asyncio.run(
        client.app.state.ingestion_tasks.add_task(
            {
                "task_id": "ing_1",
                "kb_id": created["id"],
                "owner_id": 1,
                "upload_dir": "/tmp/files",
                "work_dir": "/tmp/work",
            }
        )
    )

    response = client.delete(f"/knowledge-bases/{created['id']}/documents/d1")

    assert response.status_code == 409
    assert response.json()["code"] == "knowledge_base_busy"
    assert "d1" in repository.documents, "任务进行中不得删除，避免向量被重灌后状态错乱"
    assert not any(call[0] == "delete-field" for call in client.app.state.milvus_calls)


def test_delete_document_keeps_metadata_when_milvus_fails(context, monkeypatch) -> None:
    """先删向量再删元数据：Milvus 失败必须保留 PG 行，用户才能重试。"""
    client, repository, _ = context
    created = _create(client)
    asyncio.run(repository.sync_documents(created["id"], {"d1"}, {"d1": "讲义.md"}, {"d1": 3}))

    def boom(_name: str, _field: str, _value: str) -> None:
        raise RuntimeError("milvus down")

    monkeypatch.setattr(knowledge_service_module.milvus_client, "delete_by_field", boom)

    response = client.delete(f"/knowledge-bases/{created['id']}/documents/d1")

    assert response.status_code == 503
    assert response.json()["code"] == "document_delete_failed"
    assert "d1" in repository.documents
    assert not any(call[0] == "rm-doc-assets" for call in client.app.state.milvus_calls)


def test_delete_document_checks_owner(context) -> None:
    client, repository, current_user = context
    created = _create(client)
    asyncio.run(repository.sync_documents(created["id"], {"d1"}, {"d1": "讲义.md"}, {"d1": 3}))

    current_user["id"] = 2
    response = client.delete(f"/knowledge-bases/{created['id']}/documents/d1")

    assert response.status_code == 404
    assert "d1" in repository.documents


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
    other = client.get("/knowledge-bases").json()
    assert other["items"] == []
    assert other["total"] == 0
    assert client.get(f"/knowledge-bases/{created['id']}").status_code == 404
    assert client.patch(f"/knowledge-bases/{created['id']}", json={"name": "x"}).status_code == 404
    assert client.delete(f"/knowledge-bases/{created['id']}").status_code == 404

    assert repository.bases[created["id"]].owner_id == 1
