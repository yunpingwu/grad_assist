"""问答助手域异常：请求参数缺失与产物读取失败。"""

from __future__ import annotations

from app.web.exceptions.base import AppError


class AssistantError(AppError):
    """助手请求参数类错误统一 400。"""

    status_code = 400
    code = "assistant_error"


class MissingTextbookName(AssistantError):
    code = "missing_textbook_name"

    def __init__(self) -> None:
        super().__init__("缺少 textbook_name")


class MissingSessionId(AssistantError):
    code = "missing_session_id"

    def __init__(self) -> None:
        super().__init__("缺少 session_id")


class InvalidArtifactPath(AssistantError):
    code = "invalid_artifact_path"

    def __init__(self, message: str) -> None:
        super().__init__(message)


class ArtifactNotFound(AppError):
    status_code = 404
    code = "artifact_not_found"

    def __init__(self, message: str) -> None:
        super().__init__(message)
