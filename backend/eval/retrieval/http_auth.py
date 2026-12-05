"""评测脚本认证：走真实浏览器登录链路（session cookie + CSRF）。

评测不伪造用户身份：先调用 ``/auth/login`` 建立会话，httpx 的 cookie jar 自动
携带 session cookie；写请求再带登录响应里的 CSRF 令牌。
"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx


def auth_url(chat_url: str, path: str) -> str:
    """从 ``.../assistant/chat`` 推导同主机的认证地址。"""
    parts = urlsplit(chat_url)
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def _parsed_credentials(args: Any) -> tuple[str, str]:
    email = getattr(args, "email", "") or os.getenv("EVAL_EMAIL", "")
    password = getattr(args, "password", "") or os.getenv("EVAL_PASSWORD", "")
    return email, password


async def login_session(client: httpx.AsyncClient, chat_url: str, args: Any) -> str:
    """登录并返回 CSRF 令牌；session cookie 留在 client 的 cookie jar 里。"""
    email, password = _parsed_credentials(args)
    if not email or not password:
        raise SystemExit(
            "需要 --email/--password（也支持 EVAL_EMAIL / EVAL_PASSWORD）；"
            "评测统一走浏览器 session，旧匿名身份已删除"
        )
    response = await client.post(
        auth_url(chat_url, "/auth/login"),
        json={"email": email, "password": password},
    )
    response.raise_for_status()
    return str(response.json()["csrf_token"])
