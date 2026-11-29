"""摄入任务与上传校验异常：状态码集中在这里，services 只管抛出。"""

from __future__ import annotations

from app.web.exceptions.base import AppError
from app.web.exceptions.ingest.knowledge import KnowledgeError


class IngestionTaskNotFound(KnowledgeError):
    status_code = 404
    code = "ingestion_task_not_found"

    def __init__(self) -> None:
        super().__init__("摄入任务不存在")


class IngestionRetryNotAllowed(KnowledgeError):
    status_code = 409
    code = "ingestion_retry_not_allowed"

    def __init__(self, message: str = "该任务当前不可重试") -> None:
        super().__init__(message)


class EmptyUpload(KnowledgeError):
    status_code = 400
    code = "empty_upload"

    def __init__(self) -> None:
        super().__init__("没有收到文件")


class TooManyFiles(KnowledgeError):
    status_code = 400
    code = "too_many_files"

    def __init__(self, limit: int) -> None:
        super().__init__(f"单次最多上传 {limit} 个文件")


class UnsupportedFileType(KnowledgeError):
    status_code = 400
    code = "unsupported_file_type"

    def __init__(self, name: str) -> None:
        super().__init__(f"不支持的文件类型: {name}")


class InvalidFileName(KnowledgeError):
    status_code = 400
    code = "invalid_file_name"

    def __init__(self) -> None:
        super().__init__("文件名非法")


class EmptyFile(KnowledgeError):
    status_code = 400
    code = "empty_file"

    def __init__(self, name: str) -> None:
        super().__init__(f"文件为空: {name}")


class UploadTooLarge(AppError):
    status_code = 413
    code = "upload_too_large"

    def __init__(self, message: str) -> None:
        super().__init__(message)
