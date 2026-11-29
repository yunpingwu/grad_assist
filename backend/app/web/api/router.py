"""API 路由汇总：只装配 APIRouter；应用实例与生命周期在 ``app/main.py``。"""
from fastapi import APIRouter

from app.web.api.auth import router as auth_router
from app.web.api.images import router as images_router
from app.web.api.ingest import router as ingest_router
from app.web.api.knowledge import router as knowledge_router
from app.web.api.study import router as study_router
from app.web.api.tables import router as tables_router
from app.web.api.textbook import router as textbook_router

api_router = APIRouter()
api_router.include_router(auth_router)
api_router.include_router(knowledge_router)
api_router.include_router(ingest_router)
api_router.include_router(images_router)
api_router.include_router(tables_router)
api_router.include_router(textbook_router)
api_router.include_router(study_router)
