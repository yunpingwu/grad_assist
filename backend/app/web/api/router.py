"""API 路由汇总：按域（auth / assistant / ingest）装配，应用实例与生命周期在 ``app/main.py``。"""

from fastapi import APIRouter

from app.web.api.assistant import router as assistant_router
from app.web.api.auth import router as auth_router
from app.web.api.ingest import router as ingest_router

api_router = APIRouter()
api_router.include_router(auth_router)
api_router.include_router(assistant_router)
api_router.include_router(ingest_router)
