"""应用 CORS 装配：允许凭据时必须回显白名单 Origin，并放行 CSRF 头。

不进入 lifespan（不连 PG/Milvus）；只测中间件对预检请求的响应。
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.engine.config import auth_config
from app.main import app


def _preflight(origin: str):
    return TestClient(app).options(
        "/auth/login",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": auth_config.csrf_header_name,
        },
    )


def test_cors_allows_configured_origin_with_credentials() -> None:
    origin = auth_config.cors_origin_list[0]

    resp = _preflight(origin)

    assert resp.status_code == 200
    assert resp.headers["access-control-allow-origin"] == origin
    assert resp.headers["access-control-allow-credentials"] == "true"
    allowed_headers = resp.headers["access-control-allow-headers"].lower()
    assert auth_config.csrf_header_name.lower() in allowed_headers


def test_cors_rejects_unknown_origin() -> None:
    resp = _preflight("https://evil.example")

    assert "access-control-allow-origin" not in resp.headers
    assert resp.status_code == 400
