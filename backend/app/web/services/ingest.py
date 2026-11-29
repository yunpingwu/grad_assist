"""知识库摄入用例：上传落盘、任务状态、后台执行与文档明细同步。

任务表只记任务级计数/错误；成功入库的文档名/分块数在任务结束时同步到
``knowledge.documents``。后台任务用 ``asyncio.create_task`` 在进程内跑
LangGraph；服务重启时把残留的 queued/running 任务标失败
（见 ``recover_interrupted_tasks``），用户可重试。
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import UploadFile

from app.engine.config import knowledge_config
from app.engine.core import logger
from app.engine.core.paths import UPLOAD_ROOT
from app.engine.infra import milvus_client
from app.engine.ingestion.pipeline.graph import build_ingestion_graph
from app.engine.ingestion.utils import asset_cleanup
from app.engine.ingestion.utils.formats import SUPPORTED_SUFFIXES
from app.web.db import postgres
from app.web.exceptions.knowledge import (
    DocumentQuotaExceeded,
    EmptyFile,
    EmptyUpload,
    IngestionRetryNotAllowed,
    IngestionTaskNotFound,
    InvalidFileName,
    KnowledgeBaseBusy,
    KnowledgeBaseNotFound,
    TooManyFiles,
    UnsupportedFileType,
    UploadTooLarge,
)
from app.web.models import IngestionTask, KnowledgeBase
from app.web.repo.ingest import TERMINAL_STATUSES, IngestionTaskRepository
from app.web.repo.knowledge import KnowledgeRepository
from app.web.services.uploads import remove_kb_files, remove_task_files

# 进程内运行中的 asyncio.Task；重启后为空，由任务表状态兜底
_running: dict[str, asyncio.Task] = {}


class IngestService:
    """上传/任务用例；一个请求一个实例，后台执行用独立短会话。"""

    def __init__(
        self,
        knowledge: KnowledgeRepository,
        tasks: IngestionTaskRepository,
    ) -> None:
        self._knowledge = knowledge
        self._tasks = tasks

    async def create_task(
        self,
        owner_id: int,
        kb_id: str,
        files: list[UploadFile],
    ) -> dict[str, Any]:
        base = await self._owned_base(owner_id, kb_id)
        if await self._tasks.find_active_task(kb_id) is not None:
            raise KnowledgeBaseBusy()
        _validate_files(files)
        if base.document_count + len(files) > knowledge_config.max_documents_per_kb:
            raise DocumentQuotaExceeded(knowledge_config.max_documents_per_kb)

        task_id = f"ing_{uuid.uuid4().hex[:16]}"
        task_root = UPLOAD_ROOT / str(owner_id) / kb_id / task_id
        files_dir = task_root / "files"
        work_dir = task_root / "work"
        files_dir.mkdir(parents=True, exist_ok=False)
        work_dir.mkdir(parents=True, exist_ok=True)

        try:
            saved = await _save_files(files, files_dir)
        except Exception:
            remove_task_files(files_dir)
            raise

        try:
            task = await self._tasks.add_task(
                {
                    "task_id": task_id,
                    "kb_id": kb_id,
                    "owner_id": owner_id,
                    "status": "queued",
                    "stage": "queued",
                    "file_count": len(saved),
                    "upload_dir": str(files_dir),
                    "work_dir": str(work_dir),
                }
            )
            await self._tasks.commit()
        except Exception:
            await self._tasks.rollback()
            remove_task_files(files_dir)
            raise

        _schedule(task_id, kb_id, str(files_dir), str(work_dir), len(saved))
        logger.info(f"摄入任务已创建: {task_id} kb={kb_id} files={len(saved)}")
        return _task_dict(task)

    async def list_tasks(
        self, owner_id: int, kb_id: str, limit: int = 20
    ) -> list[dict[str, Any]]:
        await self._owned_base(owner_id, kb_id)
        tasks = await self._tasks.list_tasks(kb_id, limit=max(1, min(limit, 100)))
        return [_task_dict(task) for task in tasks]

    async def get_task(self, owner_id: int, kb_id: str, task_id: str) -> dict[str, Any]:
        await self._owned_base(owner_id, kb_id)
        return _task_dict(await self._owned_task(kb_id, task_id))

    async def cancel_task(self, owner_id: int, kb_id: str, task_id: str) -> dict[str, Any]:
        await self._owned_base(owner_id, kb_id)
        task = await self._owned_task(kb_id, task_id)
        if task.status in TERMINAL_STATUSES:
            return _task_dict(task)

        running = _running.get(task_id)
        if running is not None:
            running.cancel()
        await self._tasks.update_task(
            task_id,
            {
                "status": "cancelled",
                "stage": "finished",
                "error": "任务已取消",
                "finished_at": datetime.now(UTC),
            },
        )
        await self._tasks.commit()
        await self._tasks.refresh_task(task)
        return _task_dict(task)

    async def retry_task(self, owner_id: int, kb_id: str, task_id: str) -> dict[str, Any]:
        await self._owned_base(owner_id, kb_id)
        task = await self._owned_task(kb_id, task_id)
        if task.status not in (TERMINAL_STATUSES - {"succeeded"}):
            raise IngestionRetryNotAllowed("只有失败、部分成功或已取消的任务可以重试")
        if await self._tasks.find_active_task(kb_id) is not None:
            raise KnowledgeBaseBusy()
        if not Path(task.upload_dir).is_dir():
            raise IngestionRetryNotAllowed("上传文件已清理，无法重试，请重新上传")

        await self._tasks.update_task(
            task_id,
            {
                "status": "queued",
                "stage": "queued",
                "success_count": 0,
                "failed_count": 0,
                "error": None,
                "finished_at": None,
            },
        )
        await self._tasks.commit()
        await self._tasks.refresh_task(task)
        _schedule(task_id, kb_id, task.upload_dir, task.work_dir, task.file_count)
        logger.info(f"摄入任务重新排队: {task_id} kb={kb_id}")
        return _task_dict(task)

    async def clear_base(self, owner_id: int, kb_id: str) -> None:
        """清空 KB 内容：删任务与文档明细、重置计数、drop collection、删上传产物。

        没有单文档删除；这是移除 KB 内全部资料的唯一入口。
        """
        base = await self._owned_base(owner_id, kb_id)
        if await self._tasks.find_active_task(kb_id) is not None:
            raise KnowledgeBaseBusy()

        await self._tasks.delete_tasks(kb_id)
        await self._knowledge.delete_documents(kb_id)
        await self._knowledge.set_document_count(kb_id, 0)
        await self._tasks.commit()
        try:
            milvus_client.drop_collection(base.collection_name)
        except Exception as exc:
            logger.warning(f"清空 KB 时 Milvus collection 清理失败: {base.collection_name}: {exc}")
        try:
            await asyncio.to_thread(remove_kb_files, base.owner_id, kb_id)
        except Exception as exc:
            logger.warning(f"清空 KB 时上传目录清理失败: {kb_id}: {exc}")
        try:
            await asyncio.to_thread(asset_cleanup.delete_kb_assets, kb_id)
        except Exception as exc:
            logger.warning(f"清空 KB 时 MinIO 图片清理失败: {kb_id}: {exc}")
        logger.info(f"知识库内容已清空: {kb_id}")

    async def _owned_base(self, owner_id: int, kb_id: str) -> KnowledgeBase:
        base = await self._knowledge.get_base(kb_id)
        if base is None or base.owner_id != owner_id:
            raise KnowledgeBaseNotFound()
        return base

    async def _owned_task(self, kb_id: str, task_id: str) -> IngestionTask:
        task = await self._tasks.get_task(task_id)
        if task is None or task.kb_id != kb_id:
            raise IngestionTaskNotFound()
        return task


async def recover_interrupted_tasks() -> int:
    """lifespan 启动时调用：进程重启后残留的 queued/running 任务无法继续，标失败。"""
    postgres.init_engine()
    async with postgres.get_session_factory()() as session:
        repository = IngestionTaskRepository(session)
        try:
            count = await repository.fail_active_tasks("服务重启中断，请重试")
            await repository.commit()
        except Exception:
            await repository.rollback()
            raise
    if count:
        logger.warning(f"{count} 个摄入任务因服务重启被标记为 failed")
    return count


# ── 上传落盘 ──────────────────────────────────────────────


def _validate_files(files: list[UploadFile]) -> None:
    if not files:
        raise EmptyUpload()
    if len(files) > knowledge_config.upload_max_files:
        raise TooManyFiles(knowledge_config.upload_max_files)
    # 先校验名字/后缀再落盘，避免写一半才发现非法格式
    for upload in files:
        _safe_name(upload.filename)


def _safe_name(filename: str | None) -> str:
    raw = (filename or "").replace("\\", "/").split("/")[-1].strip()
    if not raw or raw in {".", ".."} or "\x00" in raw:
        raise InvalidFileName()
    if Path(raw).suffix.lower() not in SUPPORTED_SUFFIXES:
        raise UnsupportedFileType(raw)
    return raw


def _unique_name(name: str, used: set[str]) -> str:
    if name not in used:
        used.add(name)
        return name
    stem = Path(name).stem
    suffix = Path(name).suffix
    index = 2
    candidate = f"{stem}-{index}{suffix}"
    while candidate in used:
        index += 1
        candidate = f"{stem}-{index}{suffix}"
    used.add(candidate)
    return candidate


async def _save_files(files: list[UploadFile], destination: Path) -> list[str]:
    max_file = knowledge_config.upload_max_file_mb * 1024 * 1024
    max_total = knowledge_config.upload_max_total_mb * 1024 * 1024
    used: set[str] = set()
    saved: list[str] = []
    total = 0

    for upload in files:
        name = _unique_name(_safe_name(upload.filename), used)
        target = destination / name
        size = 0
        with target.open("wb") as handle:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                total += len(chunk)
                if size > max_file:
                    raise UploadTooLarge(
                        f"文件 {name} 超过 {knowledge_config.upload_max_file_mb}MB 上限"
                    )
                if total > max_total:
                    raise UploadTooLarge(
                        f"本次上传总大小超过 {knowledge_config.upload_max_total_mb}MB 上限"
                    )
                handle.write(chunk)
        if size == 0:
            raise EmptyFile(name)
        saved.append(name)
    return saved


# ── 后台执行 ──────────────────────────────────────────────


def _schedule(task_id: str, kb_id: str, upload_dir: str, work_dir: str, file_count: int) -> None:
    task = asyncio.create_task(
        _run_task(task_id, kb_id, upload_dir, work_dir, file_count),
        name=f"ingest:{task_id}",
    )
    _running[task_id] = task

    def _clear(finished: asyncio.Task) -> None:
        # 取消后立刻重试会复用 task_id，只清理自己那一条
        if _running.get(task_id) is finished:
            _running.pop(task_id, None)

    task.add_done_callback(_clear)


async def _run_task(
    task_id: str,
    kb_id: str,
    upload_dir: str,
    work_dir: str,
    file_count: int,
) -> None:
    await _update_task(task_id, {"status": "running", "stage": "parsing"})
    final_state: dict[str, Any] = {}
    final_status: str | None = None
    last_stage = "parsing"
    try:
        graph = build_ingestion_graph()
        inputs = {"upload_dir": upload_dir, "work_dir": work_dir, "kb_id": kb_id}
        async for state in graph.astream(inputs, stream_mode="values"):
            final_state = state
            stage = _stage_from_state(state)
            if stage != "queued" and stage != last_stage:
                await _update_task(task_id, {"stage": stage})
                last_stage = stage

        status = _terminal_status(final_state)
        final_status = status
        success = _success_count(final_state)
        error = _error_summary(final_state)
        if status != "succeeded" and not error:
            error = "摄入未完全成功"
        # 先同步明细再写终态：前端轮询到 succeeded 时资料列表已经可读
        await _sync_documents(kb_id, final_state)
        await _update_task(
            task_id,
            {
                "status": status,
                "stage": "finished",
                "success_count": success,
                "failed_count": max(file_count - success, 0),
                "error": error,
                "finished_at": datetime.now(UTC),
            },
        )
    except asyncio.CancelledError:
        await _update_task(
            task_id,
            {
                "status": "cancelled",
                "stage": "finished",
                "error": "任务已取消",
                "finished_at": datetime.now(UTC),
            },
        )
        raise
    except Exception as exc:
        logger.exception(f"摄入任务失败: {task_id}: {exc}")
        await _sync_documents(kb_id, final_state)
        await _update_task(
            task_id,
            {
                "status": "failed",
                "stage": "finished",
                "error": str(exc)[:4000],
                "finished_at": datetime.now(UTC),
            },
        )
    finally:
        if final_status == "succeeded":
            # 成功任务的源文件/产物不再需要；失败/部分成功保留给重试
            try:
                await asyncio.to_thread(remove_task_files, upload_dir)
            except Exception as exc:
                logger.warning(f"成功任务临时文件清理失败: {task_id}: {exc}")


def _stage_from_state(state: dict[str, Any]) -> str:
    if state.get("index_results"):
        return "indexing"
    if state.get("enrich_results"):
        return "indexing"
    if state.get("chunk_results"):
        return "enriching"
    if state.get("results"):
        return "chunking"
    if state.get("files_by_type"):
        return "parsing"
    return "queued"


def _terminal_status(state: dict[str, Any]) -> str:
    return {"ok": "succeeded", "partial": "partial", "failed": "failed"}.get(
        str(state.get("status") or ""), "failed"
    )


def _success_count(state: dict[str, Any]) -> int:
    return sum(
        1 for result in state.get("index_results") or [] if result.get("status") == "ok"
    )


def _error_summary(state: dict[str, Any]) -> str | None:
    """把各阶段失败压成一段任务级错误；同一 doc_id 只留第一条。"""
    parse_results = state.get("results") or []
    names = {
        str(result.get("doc_id")): Path(str(result.get("path"))).name
        for result in parse_results
        if result.get("path")
    }
    # 解析器异常里常带绝对路径；给用户看时剥掉临时目录前缀
    prefixes = [
        str(state.get(key) or "").rstrip("/")
        for key in ("upload_dir", "work_dir")
        if state.get(key)
    ]
    failures: list[str] = []
    seen: set[str] = set()
    for group in (
        parse_results,
        state.get("chunk_results") or [],
        state.get("enrich_results") or [],
        state.get("index_results") or [],
    ):
        for result in group:
            if result.get("status") == "ok":
                continue
            doc_id = str(result.get("doc_id") or "")
            if doc_id in seen:
                continue
            seen.add(doc_id)
            name = names.get(doc_id) or doc_id or "文件"
            message = str(result.get("error") or "未知错误")
            for prefix in prefixes:
                message = message.replace(f"{prefix}/", "")
            failures.append(f"{name}: {message}")
    return "; ".join(failures)[:4000] or None


async def _update_task(task_id: str, fields: dict[str, Any]) -> None:
    """后台状态落库；DB 抖动只告警，不能把原任务异常盖掉。"""
    try:
        postgres.init_engine()
        async with postgres.get_session_factory()() as session:
            repository = IngestionTaskRepository(session)
            await repository.update_task(task_id, fields)
            await repository.commit()
    except Exception as exc:
        logger.warning(f"摄入任务状态更新失败: {task_id}: {exc}")


def _filenames_by_doc_id(state: dict[str, Any]) -> dict[str, str]:
    """解析结果里的原始文件名；只有 index 成功的 doc 才会写进 documents。"""
    names: dict[str, str] = {}
    for result in state.get("results") or []:
        doc_id = str(result.get("doc_id") or "")
        path = str(result.get("path") or "")
        if doc_id and path:
            names[doc_id] = Path(path).name
    return names


def _chunk_counts_by_doc_id(state: dict[str, Any]) -> dict[str, int]:
    return {
        str(result.get("doc_id")): int(result.get("chunk_count") or 0)
        for result in state.get("index_results") or []
        if result.get("status") == "ok" and result.get("doc_id")
    }


async def _sync_documents(kb_id: str, state: dict[str, Any]) -> None:
    """任务结束后以 Milvus 的 doc_id 为准同步文档明细与 KB 计数。

    Milvus 是“哪些文档真的在库里”的唯一事实源：成功写入的先删后插会让 doc_id
    集合变化，因此按集合结果补缺/删旧；文件名只在当前任务能提供时更新。历史文档
    没有文件名可回溯，先占位，重新上传同一文件时会自动换成真实名字。
    """
    try:
        postgres.init_engine()
        async with postgres.get_session_factory()() as session:
            knowledge = KnowledgeRepository(session)
            base = await knowledge.get_base(kb_id)
            if base is None:
                return
            milvus_counts = await asyncio.to_thread(
                milvus_client.count_by_field, base.collection_name, "doc_id"
            )
            # 当前任务的分块数优先：Milvus 刚 flush 的统计可能短暂滞后
            chunk_counts = {**milvus_counts, **_chunk_counts_by_doc_id(state)}
            await knowledge.sync_documents(
                kb_id,
                set(milvus_counts),
                _filenames_by_doc_id(state),
                chunk_counts,
            )
            await knowledge.set_document_count(kb_id, len(milvus_counts))
            await knowledge.commit()
    except Exception as exc:
        logger.warning(f"知识库文档明细同步失败: {kb_id}: {exc}")


def _task_dict(task: IngestionTask) -> dict[str, Any]:
    return {
        "task_id": task.task_id,
        "kb_id": task.kb_id,
        "status": task.status,
        "stage": task.stage,
        "file_count": task.file_count,
        "success_count": task.success_count,
        "failed_count": task.failed_count,
        "error": task.error,
        "created_at": task.created_at,
        "updated_at": task.updated_at,
        "finished_at": task.finished_at,
    }
