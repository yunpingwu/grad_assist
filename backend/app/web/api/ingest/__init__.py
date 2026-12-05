"""摄入域路由：知识库元数据、上传/任务与图片/表格资产。"""

from fastapi import APIRouter

from app.web.api.ingest.images import router as images_router
from app.web.api.ingest.knowledge import router as knowledge_router
from app.web.api.ingest.tables import router as tables_router
from app.web.api.ingest.tasks import router as tasks_router

router = APIRouter()
router.include_router(knowledge_router)
router.include_router(tasks_router)
router.include_router(images_router)
router.include_router(tables_router)

__all__ = ["router"]
