"""知识库域异常：404/409 集中在这里，路由不手写状态码。"""

from __future__ import annotations

from app.web.exceptions.base import AppError


class KnowledgeError(AppError):
    status_code = 400
    code = "knowledge_error"


class KnowledgeBaseNotFound(KnowledgeError):
    status_code = 404
    code = "knowledge_base_not_found"

    def __init__(self) -> None:
        super().__init__("知识库不存在")


class KnowledgeBaseNameTaken(KnowledgeError):
    status_code = 409
    code = "knowledge_base_name_taken"

    def __init__(self) -> None:
        super().__init__("同名知识库已存在")


class DocumentNotFound(KnowledgeError):
    status_code = 404
    code = "document_not_found"

    def __init__(self) -> None:
        super().__init__("文档不存在")


class InvalidKnowledgeBaseName(KnowledgeError):
    status_code = 400
    code = "invalid_knowledge_base_name"

    def __init__(self) -> None:
        super().__init__("知识库名称不能为空")


class IngestionTaskNotFound(KnowledgeError):
    status_code = 404
    code = "ingestion_task_not_found"

    def __init__(self) -> None:
        super().__init__("摄入任务不存在")


class KnowledgeBaseBusy(KnowledgeError):
    status_code = 409
    code = "knowledge_base_busy"

    def __init__(self) -> None:
        super().__init__("知识库有正在进行的摄入任务，请等待完成")


class KnowledgeBaseQuotaExceeded(KnowledgeError):
    status_code = 409
    code = "knowledge_base_quota_exceeded"

    def __init__(self, limit: int) -> None:
        super().__init__(f"知识库数量已达上限（{limit} 个）")


class KnowledgeImageNotFound(KnowledgeError):
    status_code = 404
    code = "knowledge_image_not_found"

    def __init__(self) -> None:
        super().__init__("图片不存在")


class KnowledgeImageUnavailable(KnowledgeError):
    status_code = 503
    code = "knowledge_image_unavailable"

    def __init__(self) -> None:
        super().__init__("图片暂时不可用")


class KnowledgeTableNotFound(KnowledgeError):
    status_code = 404
    code = "knowledge_table_not_found"

    def __init__(self) -> None:
        super().__init__("表格不存在")


class KnowledgeTableUnavailable(KnowledgeError):
    status_code = 503
    code = "knowledge_table_unavailable"

    def __init__(self) -> None:
        super().__init__("表格暂时不可用")


class DocumentQuotaExceeded(KnowledgeError):
    status_code = 409
    code = "document_quota_exceeded"

    def __init__(self, limit: int) -> None:
        super().__init__(f"知识库文档数量将超过上限（{limit} 份）")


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
