"""助手产物文件路由：列目录与按行读取（路径由服务层沙箱校验）。"""

from fastapi import APIRouter, Depends

from app.web.core.dependencies import get_user_id
from app.web.exceptions.assistant import ArtifactNotFound, InvalidArtifactPath
from app.web.services import assistant as assistant_service

router = APIRouter(tags=["assistant"])


@router.get("/study/files", summary="任务产物文件列表", description="列出某任务目录内已生成的文件（相对路径 + 大小）")
async def files(task_id: str, textbook_name: str, user_id: str = Depends(get_user_id)) -> list[dict]:
    """列出某任务的全部落盘文件。"""
    return assistant_service.files(task_id, textbook_name)


@router.get("/study/file", summary="读取产物文件内容", description="读取任务目录内一份文件（路径经沙箱校验）")
async def read_file(
    task_id: str,
    textbook_name: str,
    path: str,
    user_id: str = Depends(get_user_id),
) -> dict:
    """读取一份文件内容（前端预览用）。"""
    try:
        return assistant_service.read_file(task_id, textbook_name, path)
    except ValueError as exc:
        raise InvalidArtifactPath(str(exc)) from exc
    except FileNotFoundError as exc:
        raise ArtifactNotFound(str(exc)) from exc
