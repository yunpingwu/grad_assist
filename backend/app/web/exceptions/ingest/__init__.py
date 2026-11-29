"""摄入域异常：知识库元数据与摄入任务/上传校验两组。"""

from app.web.exceptions.ingest.knowledge import (
    DocumentNotFound,
    DocumentQuotaExceeded,
    InvalidKnowledgeBaseName,
    KnowledgeBaseBusy,
    KnowledgeBaseNameTaken,
    KnowledgeBaseNotFound,
    KnowledgeBaseQuotaExceeded,
    KnowledgeError,
    KnowledgeImageNotFound,
    KnowledgeImageUnavailable,
    KnowledgeTableNotFound,
    KnowledgeTableUnavailable,
)
from app.web.exceptions.ingest.tasks import (
    EmptyFile,
    EmptyUpload,
    IngestionRetryNotAllowed,
    IngestionTaskNotFound,
    InvalidFileName,
    TooManyFiles,
    UnsupportedFileType,
    UploadTooLarge,
)

__all__ = [
    "DocumentNotFound",
    "DocumentQuotaExceeded",
    "EmptyFile",
    "EmptyUpload",
    "IngestionRetryNotAllowed",
    "IngestionTaskNotFound",
    "InvalidFileName",
    "InvalidKnowledgeBaseName",
    "KnowledgeBaseBusy",
    "KnowledgeBaseNameTaken",
    "KnowledgeBaseNotFound",
    "KnowledgeBaseQuotaExceeded",
    "KnowledgeError",
    "KnowledgeImageNotFound",
    "KnowledgeImageUnavailable",
    "KnowledgeTableNotFound",
    "KnowledgeTableUnavailable",
    "TooManyFiles",
    "UnsupportedFileType",
    "UploadTooLarge",
]
