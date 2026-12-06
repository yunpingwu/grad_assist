"""知识库图片路由：属主校验、路径校验与 MinIO 流式返回。"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.web.api.ingest.images import router as images_router
from app.web.core.dependencies import get_current_user_id, get_knowledge_service
from app.web.exceptions.handlers import register_exception_handlers
from app.web.services.ingest import KnowledgeService
from app.web.services.ingest import knowledge as knowledge_service_module
from tests.web.fakes import FakeIngestionTaskRepository, FakeKnowledgeRepository

KB_ID = "kb_test"
DOC_ID = "0123456789abcdef"
FILENAME = "abcdef0123456789.jpg"
URL = f"/kb-images/{KB_ID}/{DOC_ID}/{FILENAME}"


class FakeObject:
    headers = {"Content-Length": "4", "Content-Type": "image/jpeg"}

    def __init__(self) -> None:
        self.closed = False
        self.released = False

    def stream(self, amount: int):
        yield b"jpeg"

    def close(self) -> None:
        self.closed = True

    def release_conn(self) -> None:
        self.released = True


@pytest.fixture()
def context(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, dict, list[str]]]:
    repository = FakeKnowledgeRepository()
    current_user = {"id": 1}
    opened: list[str] = []

    monkeypatch.setattr(
        knowledge_service_module.minio_client,
        "open_object",
        lambda object_key: opened.append(object_key) or FakeObject(),
    )

    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(images_router)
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


def test_get_image_streams_with_cache_headers(context) -> None:
    client, _, opened = context

    response = client.get(URL)

    assert response.status_code == 200, response.text
    assert response.content == b"jpeg"
    assert response.headers["content-type"] == "image/jpeg"
    assert response.headers["cache-control"] == "private, max-age=3600"
    assert opened == [f"kb/{KB_ID}/{DOC_ID}/images/{FILENAME}"]


def test_get_image_requires_kb_owner(context) -> None:
    client, current_user, opened = context
    current_user["id"] = 2

    response = client.get(URL)

    assert response.status_code == 404
    assert opened == []


def test_get_image_rejects_bad_path(context) -> None:
    client, _, opened = context

    response = client.get(f"/kb-images/{KB_ID}/{DOC_ID}/../../etc/passwd")

    assert response.status_code == 404
    assert opened == []


def test_get_image_missing_object_returns_404(context, monkeypatch) -> None:
    client, _, _ = context
    monkeypatch.setattr(knowledge_service_module.minio_client, "open_object", lambda object_key: None)

    response = client.get(URL)

    assert response.status_code == 404
    assert response.json()["code"] == "knowledge_image_not_found"
