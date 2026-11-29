"""全局限流器（slowapi）：按会话 ID 限流，未登录回退 IP。

为什么按 session 而不是 user_id：slowapi 的 key_func 在 FastAPI 依赖之前执行，
拿不到 ``get_current_user``；用 HttpOnly cookie 里的不透明 session ID 做哈希键，
不查库也能区分浏览器会话。memory:// 只在单进程内有效，多 worker 需换 Redis。
"""

from __future__ import annotations

import hashlib

from fastapi import Request
from slowapi import Limiter

from app.engine.config import auth_config, rate_limit_config


def rate_limit_key(request: Request) -> str:
    session_id = request.cookies.get(auth_config.session_cookie_name)
    if session_id:
        digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]
        return f"session:{digest}"
    host = request.client.host if request.client else "unknown"
    return f"ip:{host}"


limiter = Limiter(
    key_func=rate_limit_key,
    storage_uri=rate_limit_config.storage_uri,
    enabled=rate_limit_config.enabled,
    headers_enabled=False,
    key_prefix="gradassist",
)

# web/api 不能直接 import app.engine；限流值在这里转出
LOGIN_LIMIT = rate_limit_config.login
UPLOAD_LIMIT = rate_limit_config.upload
MUTATION_LIMIT = rate_limit_config.mutation

