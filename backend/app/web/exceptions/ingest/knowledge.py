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


class KnowledgeBaseBusy(KnowledgeError):
    status_code = 409
    code = "knowledge_base_busy"

    def __init__(self) -> None:
        super().__init__("知识库有正在进行的摄入任务，请等待完成")


class DocumentDeleteFailed(KnowledgeError):
    status_code = 503
    code = "document_delete_failed"

    def __init__(self) -> None:
        super().__init__("删除资料失败，请稍后重试")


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
