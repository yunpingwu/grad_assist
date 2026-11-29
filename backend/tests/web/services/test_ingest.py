"""摄入服务：上传落盘、任务状态、后台执行状态机与计数刷新。

不连 PG/Milvus/模型：仓储用内存假件，图用 FakeGraph，计数刷新与调度打桩。
"""

from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path

import pytest
from fastapi import UploadFile

from app.web.exceptions.ingest import (
    DocumentQuotaExceeded,
    EmptyFile,
    IngestionRetryNotAllowed,
    KnowledgeBaseBusy,
    KnowledgeBaseNotFound,
    TooManyFiles,
    UnsupportedFileType,
    UploadTooLarge,
)
from app.web.services.ingest import IngestService
from app.web.services.ingest import tasks as ingest_module
from tests.web.fakes import FakeIngestionTaskRepository, FakeKnowledgeRepository

KB_ID = "kb_test"
OWNER_ID = 1


def _upload(name: str, content: bytes = b"# A\n") -> UploadFile:
    return UploadFile(file=BytesIO(content), filename=name)


def _seed_kb(repository: FakeKnowledgeRepository, owner_id: int = OWNER_ID) -> None:
    asyncio.run(
        repository.add_base(
            {
                "kb_id": KB_ID,
                "owner_id": owner_id,
                "name": "测试库",
                "description": "",
                "collection_name": "kb_phys",
            }
        )
    )


@pytest.fixture()
def context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    upload_root = tmp_path / "uploads"
    monkeypatch.setattr(ingest_module, "UPLOAD_ROOT", upload_root)
    from app.web.services.ingest import uploads as uploads_module

    monkeypatch.setattr(uploads_module, "UPLOAD_ROOT", upload_root)
    scheduled: list[tuple] = []
    monkeypatch.setattr(ingest_module, "_schedule", lambda *args: scheduled.append(args))
    knowledge = FakeKnowledgeRepository()
    tasks = FakeIngestionTaskRepository()
    _seed_kb(knowledge)
    service = IngestService(knowledge, tasks)
    return service, knowledge, tasks, scheduled, upload_root


def test_create_task_writes_files_and_schedules(context) -> None:
    service, _, tasks, scheduled, upload_root = context

    task = asyncio.run(service.create_task(OWNER_ID, KB_ID, [_upload("a.md"), _upload("b.txt", b"plain")]))

    assert task["status"] == "queued"
    assert task["stage"] == "queued"
    assert task["file_count"] == 2
    assert task["success_count"] == 0
    assert task["failed_count"] == 0
    row = tasks.tasks[task["task_id"]]
    assert Path(row.upload_dir).is_dir()
    assert sorted(path.name for path in Path(row.upload_dir).iterdir()) == ["a.md", "b.txt"]
    assert Path(row.work_dir).is_dir()
    assert upload_root in Path(row.upload_dir).parents
    assert len(scheduled) == 1
    assert scheduled[0][0] == task["task_id"]
    assert scheduled[0][4] == 2


def test_create_task_dedupes_duplicate_names(context) -> None:
    service, _, tasks, _, _ = context

    task = asyncio.run(
        service.create_task(OWNER_ID, KB_ID, [_upload("a.md"), _upload("a.md", b"second")])
    )

    names = sorted(path.name for path in Path(tasks.tasks[task["task_id"]].upload_dir).iterdir())
    assert names == ["a-2.md", "a.md"]


def test_create_task_requires_owned_kb(context) -> None:
    service, _, _, _, _ = context

    with pytest.raises(KnowledgeBaseNotFound):
        asyncio.run(service.create_task(2, KB_ID, [_upload("a.md")]))


def test_create_task_rejects_active_task(context) -> None:
    service, _, tasks, _, _ = context
    asyncio.run(
        tasks.add_task(
            {
                "task_id": "ing_running",
                "kb_id": KB_ID,
                "owner_id": OWNER_ID,
                "status": "running",
                "upload_dir": "/tmp/u",
                "work_dir": "/tmp/w",
            }
        )
    )

    with pytest.raises(KnowledgeBaseBusy):
        asyncio.run(service.create_task(OWNER_ID, KB_ID, [_upload("a.md")]))


def test_create_task_rejects_unsupported_type_and_empty_file(context) -> None:
    service, _, tasks, _, _ = context

    with pytest.raises(UnsupportedFileType):
        asyncio.run(service.create_task(OWNER_ID, KB_ID, [_upload("a.exe", b"x")]))
    with pytest.raises(EmptyFile):
        asyncio.run(service.create_task(OWNER_ID, KB_ID, [_upload("a.md", b"")]))
    assert tasks.tasks == {}


def test_create_task_enforces_file_count_and_size(context, monkeypatch) -> None:
    service, _, _, _, _ = context
    monkeypatch.setattr(ingest_module.knowledge_config, "upload_max_files", 1)

    with pytest.raises(TooManyFiles):
        asyncio.run(service.create_task(OWNER_ID, KB_ID, [_upload("a.md"), _upload("b.md")]))

    monkeypatch.setattr(ingest_module.knowledge_config, "upload_max_files", 10)
    monkeypatch.setattr(ingest_module.knowledge_config, "upload_max_file_mb", 1)
    with pytest.raises(UploadTooLarge):
        asyncio.run(
            service.create_task(OWNER_ID, KB_ID, [_upload("a.md", b"x" * (1024 * 1024 + 1))])
        )


def test_create_task_enforces_document_quota(context, monkeypatch) -> None:
    service, knowledge, _, _, _ = context
    knowledge.bases[KB_ID].document_count = 1
    monkeypatch.setattr(ingest_module.knowledge_config, "max_documents_per_kb", 1)

    with pytest.raises(DocumentQuotaExceeded):
        asyncio.run(service.create_task(OWNER_ID, KB_ID, [_upload("a.md")]))


def test_cancel_and_retry_task(context) -> None:
    service, _, tasks, scheduled, _ = context
    task = asyncio.run(service.create_task(OWNER_ID, KB_ID, [_upload("a.md")]))
    task_id = task["task_id"]
    tasks.tasks[task_id].status = "running"

    cancelled = asyncio.run(service.cancel_task(OWNER_ID, KB_ID, task_id))
    assert cancelled["status"] == "cancelled"
    assert cancelled["stage"] == "finished"

    retried = asyncio.run(service.retry_task(OWNER_ID, KB_ID, task_id))
    assert retried["status"] == "queued"
    assert retried["error"] is None
    assert len(scheduled) == 2

    tasks.tasks[task_id].status = "succeeded"
    with pytest.raises(IngestionRetryNotAllowed):
        asyncio.run(service.retry_task(OWNER_ID, KB_ID, task_id))


def test_stage_and_summary_helpers() -> None:
    assert ingest_module._stage_from_state({}) == "queued"
    assert ingest_module._stage_from_state({"files_by_type": {"md": ["a"]}}) == "parsing"
    assert ingest_module._stage_from_state({"results": [{"status": "ok"}]}) == "chunking"
    assert ingest_module._stage_from_state({"chunk_results": [{"status": "ok"}]}) == "enriching"
    assert ingest_module._stage_from_state({"enrich_results": [{"status": "ok"}]}) == "indexing"
    # index 结果先停在 indexing，终态由任务更新统一写 finished
    assert ingest_module._stage_from_state({"index_results": [{"status": "ok"}]}) == "indexing"

    state = {
        "upload_dir": "/tmp/uploads/task/files",
        "results": [
            {
                "doc_id": "d1",
                "path": "/tmp/a.md",
                "status": "failed",
                "error": "解析失败: /tmp/uploads/task/files/a.md",
            }
        ],
        "chunk_results": [{"doc_id": "d2", "status": "failed", "error": "切分失败"}],
        "index_results": [
            {
                "doc_id": "d1",
                "status": "failed",
                "error": "读取失败: /tmp/uploads/task/files/a.md",
            }
        ],
    }
    assert ingest_module._success_count(state) == 0
    summary = ingest_module._error_summary(state)
    assert "a.md: 解析失败" in summary
    assert "d2: 切分失败" in summary
    # 同一 doc 只留第一条，避免一处失败在三阶段重复出现（d1 的索引失败不再追加）
    assert len(summary.split("; ")) == 2
    assert "/tmp/uploads/task/files" not in summary

    names = ingest_module._filenames_by_doc_id(
        {"results": [{"doc_id": "d1", "path": "/tmp/a.md", "status": "ok"}]}
    )
    assert names == {"d1": "a.md"}
    counts = ingest_module._chunk_counts_by_doc_id(
        {
            "index_results": [
                {"doc_id": "d1", "status": "ok", "chunk_count": 3},
                {"doc_id": "d2", "status": "failed", "chunk_count": 9},
            ]
        }
    )
    assert counts == {"d1": 3}


class FakeGraph:
    def __init__(self, states: list[dict] | None = None, error: Exception | None = None) -> None:
        self.states = states or []
        self.error = error

    async def astream(self, inputs: dict, stream_mode: str):
        assert inputs["kb_id"] == KB_ID
        assert stream_mode == "values"
        for state in self.states:
            yield state
        if self.error is not None:
            raise self.error


def test_run_task_success_updates_task_and_count(monkeypatch) -> None:
    updates: list[dict] = []
    refreshed: list[str] = []
    cleaned: list[str] = []

    async def fake_update(_task_id: str, fields: dict) -> None:
        updates.append(fields)

    async def fake_refresh(kb_id: str, _state: dict) -> None:
        refreshed.append(kb_id)

    graph = FakeGraph(
        [
            {"files_by_type": {"md": ["a"]}},
            {"files_by_type": {"md": ["a"]}, "results": [{"doc_id": "d1", "status": "ok"}]},
            {
                "files_by_type": {"md": ["a"]},
                "results": [{"doc_id": "d1", "status": "ok"}],
                "chunk_results": [{"doc_id": "d1", "status": "ok"}],
                "enrich_results": [{"doc_id": "d1", "status": "ok"}],
                "index_results": [{"doc_id": "d1", "status": "ok"}],
                "status": "ok",
            },
        ]
    )
    monkeypatch.setattr(ingest_module, "build_ingestion_graph", lambda: graph)
    monkeypatch.setattr(ingest_module, "_update_task", fake_update)
    monkeypatch.setattr(ingest_module, "_sync_documents", fake_refresh)
    monkeypatch.setattr(ingest_module, "remove_task_files", lambda path: cleaned.append(path))

    asyncio.run(ingest_module._run_task("ing_1", KB_ID, "/tmp/u", "/tmp/w", file_count=2))

    assert updates[0] == {"status": "running", "stage": "parsing"}
    final = updates[-1]
    assert final["status"] == "succeeded"
    assert final["stage"] == "finished"
    assert final["success_count"] == 1
    assert final["failed_count"] == 1
    assert final["error"] is None
    assert refreshed == [KB_ID]
    assert cleaned == ["/tmp/u"]


def test_run_task_failure_records_error(monkeypatch) -> None:
    updates: list[dict] = []
    cleaned: list[str] = []

    async def fake_update(_task_id: str, fields: dict) -> None:
        updates.append(fields)

    async def fake_refresh(_kb_id: str, _state: dict) -> None:
        return None

    monkeypatch.setattr(ingest_module, "build_ingestion_graph", lambda: FakeGraph(error=RuntimeError("milvus down")))
    monkeypatch.setattr(ingest_module, "_update_task", fake_update)
    monkeypatch.setattr(ingest_module, "_sync_documents", fake_refresh)
    monkeypatch.setattr(ingest_module, "remove_task_files", lambda path: cleaned.append(path))

    asyncio.run(ingest_module._run_task("ing_1", KB_ID, "/tmp/u", "/tmp/w", file_count=1))

    assert updates[-1]["status"] == "failed"
    assert "milvus down" in updates[-1]["error"]
    assert cleaned == []  # 失败任务保留文件，允许重试


def test_clear_base_removes_tasks_and_files(context, monkeypatch) -> None:
    service, knowledge, tasks, _, _ = context
    task = asyncio.run(service.create_task(OWNER_ID, KB_ID, [_upload("a.md")]))
    task_id = task["task_id"]
    tasks.tasks[task_id].status = "succeeded"
    knowledge.bases[KB_ID].document_count = 1
    asyncio.run(
        knowledge.sync_documents(KB_ID, {"d1"}, {"d1": "a.md"}, {"d1": 2})
    )
    dropped: list[str] = []
    removed: list[tuple[int, str]] = []
    monkeypatch.setattr(
        ingest_module.milvus_client, "drop_collection", lambda name: dropped.append(name)
    )
    monkeypatch.setattr(
        ingest_module,
        "remove_kb_files",
        lambda owner_id, kb_id: removed.append((owner_id, kb_id)),
    )
    removed_images: list[str] = []
    monkeypatch.setattr(
        ingest_module.asset_cleanup,
        "delete_kb_assets",
        lambda kb_id: removed_images.append(kb_id),
    )

    asyncio.run(service.clear_base(OWNER_ID, KB_ID))

    assert tasks.tasks == {}
    assert knowledge.documents == {}
    assert knowledge.bases[KB_ID].document_count == 0
    assert dropped == ["kb_phys"]
    assert removed == [(OWNER_ID, KB_ID)]
    assert removed_images == [KB_ID]
