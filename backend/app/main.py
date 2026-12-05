"""进程唯一入口与组合根：``cd backend && uv run python -m app.main``。

必须用 ``-m`` 方式运行，Python 才会把 ``backend/`` 放进 ``sys.path``、让 ``app``
成为可导入包；直接执行 ``python app/main.py`` 时，``sys.path[0]`` 会变成脚本
所在目录，``from app...`` 必然失败。

FastAPI 实例、lifespan 与路由装配都在本模块（组合根），``app/web`` 只保留分层
实现（api / services / repo / models / schemas / core）。Docker CMD 与 README
都以这个模块为准。

不要在 import 本模块时建图/连库：``AsyncPostgresSaver`` 要求运行中的事件循环，
因此全部初始化都在 ``lifespan`` 内完成。
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware

from app.engine.config import auth_config
from app.engine.core import logger
from app.web.api.router import api_router
from app.web.core.limits import enforce_request_size
from app.web.core.rate_limit import limiter
from app.web.exceptions.handlers import register_exception_handlers

__all__ = ["app"]


async def _warmup_local_models() -> None:
    """预热本地 embedding / reranker 单例，把冷启动延迟消化在启动阶段。

    两个模型均为懒加载单例，若不预热，首个检索/精排请求会背数秒~十几秒的权重
    加载与首次前向开销。预热失败仅告警降级，不阻断启动（回退到首个请求懒加载）。
    """
    # 延迟导入：仅预热阶段加载模型模块，保持启动装配轻量
    from app.engine.ml.embedding import agenerate_embeddings

    try:
        await agenerate_embeddings(["__warmup__"])
        logger.info("BGE-M3 embedding 模型预热完成")
    except Exception as exc:
        logger.warning(f"embedding 模型预热失败，首个检索请求将懒加载: {exc}")

    #try:
    #    await arerank_scores("__warmup__", ["__warmup__"])
    #    logger.info("BGE-Reranker 模型预热完成")
    #except Exception as exc:
    #    logger.warning(f"reranker 模型预热失败，首个 deep 请求将懒加载: {exc}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：初始化 checkpoint、SQLAlchemy 引擎与本地模型，退出时释放连接。

    认证表不在进程内创建；新环境先执行 ``sql/init.sql``。
    """
    from app.engine.infra import postgres_client
    from app.web.core.lifecycle import validate_auth_config
    from app.web.db import postgres as app_db
    from app.web.services import assistant as assistant_service
    from app.web.services import ingest as ingest_service

    await postgres_client.open_pools()
    try:
        validate_auth_config()
        # 业务表引擎与 checkpoint 池分开：前者走 SQLAlchemy，后者是 LangGraph 的硬性要求
        app_db.init_engine()
        # 进程重启后残留的摄入任务无法继续，启动时统一标失败，等待用户重试
        await ingest_service.recover_interrupted_tasks()

        # AsyncPostgresSaver 构造时要求运行中的事件循环，图只能在 lifespan 内装配；
        # setup() 建表（幂等），必须在接收请求前完成。教材摄入图已删除，新流水线
        # 在 Stage 4 接入 web 后再恢复 textbook/ingestion schema 的 checkpointer。
        assistant_service.init_graph(postgres_client.get_assistant_pool())
        await assistant_service.setup_checkpointer()

        await _warmup_local_models()
        yield
    finally:
        from app.engine.infra import milvus_client, minio_client

        milvus_client.disconnect_milvus()
        minio_client.disconnect_minio()
        await app_db.dispose_engine()
        await postgres_client.close_pools()
        logger.info("外部连接已优雅释放")


app = FastAPI(
    title="Textbook Assistant",
    description="一个将教材向量化后存储入向量数据库的langgraph流程",
    version="0.1.0",
    lifespan=lifespan,
)

# 业务异常（AppError）→ JSON {detail, code}；认证路由不再手写状态码映射
register_exception_handlers(app)
app.state.limiter = limiter

# 请求体预检放在 CORS 内层，保证 413 也带跨域头；CORS 后添加、在栈顶生效
app.middleware("http")(enforce_request_size)

# 允许携带 cookie 的跨域必须回显具体 Origin（"*" 与 credentials 不兼容）；
# 方法/请求头也给白名单，刷新与登出额外需要 CSRF 头。
app.add_middleware(
    CORSMiddleware,
    allow_origins=auth_config.cors_origin_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Accept", "Content-Type", auth_config.csrf_header_name],
)

# 教材摄入与统一教材助手路由：共享同一 app、端口与 CORS
app.include_router(api_router)


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
