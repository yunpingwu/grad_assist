"""slowapi 限流：第 N+1 次请求返回统一 JSON 429，并带 Retry-After。"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from app.web.core import rate_limit
from app.web.exceptions.handlers import register_exception_handlers


def test_rate_limit_returns_unified_429() -> None:
    limiter = rate_limit.limiter
    limiter.enabled = True
    limiter.reset()

    app = FastAPI()
    app.state.limiter = limiter
    register_exception_handlers(app)

    @app.get("/limited")
    @limiter.limit("2/minute")
    async def limited(request: Request) -> dict:
        return {"ok": True}

    with TestClient(app) as client:
        assert client.get("/limited").status_code == 200
        assert client.get("/limited").status_code == 200
        blocked = client.get("/limited")

    assert blocked.status_code == 429
    assert blocked.json() == {
        "detail": "请求过于频繁，请稍后再试",
        "code": "rate_limit_exceeded",
    }
    assert blocked.headers["retry-after"] == "60"
    limiter.reset()
    limiter.enabled = False
