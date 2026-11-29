"""摄入路由：上传 multipart、任务查询/取消/重试。服务用内存假件。"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.web.api.ingest.tasks import router as ingest_router
from app.web.core.dependencies import get_current_user_id, get_ingest_service, verify_csrf
from app.web.exceptions.handlers import register_exception_handlers

KB_ID = "kb_test"


def _task(status: str = "queued", stage: str = "queued") -> dict:
    now = datetime.now(UTC)
    return {
        "task_id": "ing_1",
        "kb_id": KB_ID,
        "status": status,
        "stage": stage,
        "file_count": 2,
        "success_count": 0,
        "failed_count": 0,
        "error": None,
        "created_at": now,
        "updated_at": now,
        "finished_at": None,
    }


class FakeIngestService:
    def __init__(self) -> None:
        self.uploaded: list[str] = []
        self.calls: list[str] = []

    async def create_task(self, _user_id: int, _kb_id: str, files) -> dict:
        self.uploaded = [upload.filename or "" for upload in files]
        self.calls.append("create")
        return _task()

    async def list_tasks(self, _user_id: int, _kb_id: str, limit: int = 20) -> list[dict]:
        self.calls.append("list")
        return [_task()]

    async def get_task(self, _user_id: int, _kb_id: str, _task_id: str) -> dict:
        self.calls.append("get")
        return _task("running", "indexing")

    async def cancel_task(self, _user_id: int, _kb_id: str, _task_id: str) -> dict:
        self.calls.append("cancel")
        return _task("cancelled", "finished")

    async def retry_task(self, _user_id: int, _kb_id: str, _task_id: str) -> dict:
        self.calls.append("retry")
        return _task()

    async def clear_base(self, _user_id: int, _kb_id: str) -> None:
        self.calls.append("clear")
        return None


@pytest.fixture()
def context() -> Iterator[tuple[TestClient, FakeIngestService]]:
    service = FakeIngestService()
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(ingest_router)
    app.dependency_overrides[get_current_user_id] = lambda: 1
    app.dependency_overrides[get_ingest_service] = lambda: service
    app.dependency_overrides[verify_csrf] = lambda: None
    with TestClient(app) as client:
        yield client, service


def test_upload_accepts_multipart_files(context) -> None:
    client, service = context

    response = client.post(
        f"/knowledge-bases/{KB_ID}/documents",
        files=[
            ("files", ("a.md", b"# A", "text/markdown")),
            ("files", ("b.txt", b"plain", "text/plain")),
        ],
    )

    assert response.status_code == 202, response.text
    assert response.json()["task_id"] == "ing_1"
    assert service.uploaded == ["a.md", "b.txt"]


def test_upload_without_files_is_validation_error(context) -> None:
    client, _ = context

    response = client.post(f"/knowledge-bases/{KB_ID}/documents")

    assert response.status_code == 422


def test_task_list_get_cancel_retry(context) -> None:
    client, service = context

    listed = client.get(f"/knowledge-bases/{KB_ID}/tasks?limit=5")
    assert listed.status_code == 200
    assert listed.json()[0]["task_id"] == "ing_1"

    detail = client.get(f"/knowledge-bases/{KB_ID}/tasks/ing_1")
    assert detail.status_code == 200
    assert detail.json()["stage"] == "indexing"

    cancelled = client.post(f"/knowledge-bases/{KB_ID}/tasks/ing_1/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"

    retried = client.post(f"/knowledge-bases/{KB_ID}/tasks/ing_1/retry")
    assert retried.status_code == 202
    assert retried.json()["status"] == "queued"

    cleared = client.post(f"/knowledge-bases/{KB_ID}/clear")
    assert cleared.status_code == 204
    assert service.calls == ["list", "get", "cancel", "retry", "clear"]
