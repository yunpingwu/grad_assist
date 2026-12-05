"""问答助手域异常：产物读取失败。"""

from __future__ import annotations

from app.web.exceptions.base import AppError


class AssistantError(AppError):
    """助手产物类错误统一 400。"""

    status_code = 400
    code = "assistant_error"


class InvalidArtifactPath(AssistantError):
    code = "invalid_artifact_path"

    def __init__(self, message: str) -> None:
        super().__init__(message)


class ArtifactNotFound(AppError):
    status_code = 404
    code = "artifact_not_found"

    def __init__(self, message: str) -> None:
        super().__init__(message)
