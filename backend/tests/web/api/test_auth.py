"""认证路由：注册/登录/会话/CSRF/登出。真实 AuthService + 内存仓储。

登录后响应体不出现 session ID 或任何 token；session ID 只走 HttpOnly cookie，
CSRF 走响应体同步令牌。这里钉住 cookie 属性、会话撤销和 CSRF 校验。
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.engine.config import auth_config
from app.web.api.auth import router as auth_router
from app.web.core import security
from app.web.core.dependencies import get_auth_service
from app.web.exceptions.handlers import register_exception_handlers
from app.web.services.auth import AuthService
from tests.web.fakes import FakeAuthRepository


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr(security, "BCRYPT_ROUNDS", 4)
    security.dummy_hash.cache_clear()

    repo = FakeAuthRepository()
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(auth_router)
    app.dependency_overrides[get_auth_service] = lambda: AuthService(repo)
    app.state.auth_repo = repo
    with TestClient(app) as test_client:
        yield test_client


def _register(client: TestClient, email: str = "a@example.com", password: str = "password-123"):
    return client.post(
        "/auth/register",
        json={"email": email, "password": password, "nickname": "A"},
    )


def _login(client: TestClient, email: str = "a@example.com", password: str = "password-123"):
    return client.post("/auth/login", json={"email": email, "password": password})


def _csrf(client: TestClient) -> str:
    token = client.cookies.get(auth_config.session_cookie_name)
    assert token, "登录/注册后应下发会话 cookie"
    # CSRF 不在 cookie 里，必须从登录/会话响应体取；测试里用 /auth/session 重新拿
    resp = client.get("/auth/session")
    assert resp.status_code == 200
    return resp.json()["csrf_token"]


def _set_cookie(resp: httpx.Response, name: str) -> str:
    for header in resp.headers.get_list("set-cookie"):
        if header.startswith(f"{name}="):
            return header
    raise AssertionError(f"响应缺少 {name} cookie：{resp.headers.get_list('set-cookie')}")


def _replace_session_cookie(client: TestClient, value: str) -> None:
    client.cookies.clear()
    client.cookies.set(auth_config.session_cookie_name, value)


def test_register_sets_session_cookie_and_returns_csrf(client: TestClient) -> None:
    resp = _register(client)

    assert resp.status_code == 201
    body = resp.json()
    assert body["user"]["email"] == "a@example.com"
    assert body["csrf_token"]
    assert body["expires_in"] > 0
    assert set(body) == {"user", "csrf_token", "expires_in"}, "响应体只能有用户、CSRF、过期时间"

    cookie = _set_cookie(resp, auth_config.session_cookie_name)
    assert "HttpOnly" in cookie
    assert "Path=/" in cookie
    assert "Max-Age=" in cookie
    assert f"SameSite={auth_config.cookie_samesite}" in cookie
    assert client.cookies.get(auth_config.session_cookie_name)


def test_duplicate_register_conflicts(client: TestClient) -> None:
    assert _register(client).status_code == 201

    resp = _register(client)

    assert resp.status_code == 409
    assert resp.json()["code"] == "email_already_registered"


def test_weak_password_rejected(client: TestClient) -> None:
    resp = _register(client, password="short")

    assert resp.status_code == 400
    assert resp.json()["code"] == "weak_password"


def test_login_success_and_failure(client: TestClient) -> None:
    _register(client)

    ok = _login(client, email="A@Example.com")
    assert ok.status_code == 200
    assert ok.json()["csrf_token"]
    assert set(ok.json()) == {"user", "csrf_token", "expires_in"}
    assert client.cookies.get(auth_config.session_cookie_name)

    bad = _login(client, password="wrong")
    assert bad.status_code == 401
    assert bad.json()["code"] == "invalid_credentials"


def test_login_rejects_untrusted_origin(client: TestClient) -> None:
    _register(client)
    payload = {"email": "a@example.com", "password": "password-123"}

    evil = client.post("/auth/login", json=payload, headers={"Origin": "https://evil.example"})
    assert evil.status_code == 403
    assert evil.json()["code"] == "csrf_validation_failed"

    allowed = client.post(
        "/auth/login",
        json=payload,
        headers={"Origin": auth_config.cors_origin_list[0]},
    )
    assert allowed.status_code == 200


def test_session_and_csrf_require_cookie(client: TestClient) -> None:
    body = _register(client).json()

    session = client.get("/auth/session")
    assert session.status_code == 200
    assert session.json()["user"]["email"] == "a@example.com"
    assert session.json()["csrf_token"] == body["csrf_token"]
    assert session.headers["cache-control"] == "no-store"

    csrf = client.get("/auth/csrf")
    assert csrf.status_code == 200
    assert csrf.json()["csrf_token"] == body["csrf_token"]

    client.cookies.clear()
    missing = client.get("/auth/session")
    assert missing.status_code == 401
    assert missing.json()["code"] == "authentication_required"


def test_me_uses_session_and_rejects_invalid_session(client: TestClient) -> None:
    _register(client)

    ok = client.get("/auth/me")
    assert ok.status_code == 200
    assert ok.json()["email"] == "a@example.com"

    client.cookies.set(auth_config.session_cookie_name, "not-a-session")
    invalid_session = client.get("/auth/me")
    assert invalid_session.status_code == 401
    assert invalid_session.json()["code"] == "invalid_session"


def test_me_requires_session(client: TestClient) -> None:
    missing = client.get("/auth/me")
    assert missing.status_code == 401
    assert missing.json()["code"] == "authentication_required"


def test_expired_session_rejected(client: TestClient) -> None:
    _register(client)
    repo: FakeAuthRepository = client.app.state.auth_repo
    repo.sessions[0].absolute_expires_at = datetime.now(UTC) - timedelta(seconds=1)

    resp = client.get("/auth/session")

    assert resp.status_code == 401
    assert resp.json()["code"] == "invalid_session"


def test_logout_requires_csrf_and_revokes_session(client: TestClient) -> None:
    _register(client)
    old_session = client.cookies.get(auth_config.session_cookie_name)
    assert old_session
    csrf = _csrf(client)

    missing = client.post("/auth/logout")
    assert missing.status_code == 403
    assert missing.json()["code"] == "csrf_validation_failed"

    wrong = client.post("/auth/logout", headers={auth_config.csrf_header_name: "wrong"})
    assert wrong.status_code == 403

    # 非 ASCII 头不能让 compare_digest 抛 TypeError 变成 500（httpx 只收 bytes）
    malformed = client.post(
        "/auth/logout", headers={auth_config.csrf_header_name: b"\xe9"}
    )
    assert malformed.status_code == 403
    assert malformed.json()["code"] == "csrf_validation_failed"

    out = client.post("/auth/logout", headers={auth_config.csrf_header_name: csrf})
    assert out.status_code == 204
    cleared = _set_cookie(out, auth_config.session_cookie_name)
    assert "Max-Age=0" in cleared

    _replace_session_cookie(client, old_session)
    replay = client.get("/auth/session")
    assert replay.status_code == 401
    assert replay.json()["code"] == "invalid_session"


def test_logout_without_session_returns_401(client: TestClient) -> None:
    _register(client)
    csrf = _csrf(client)
    client.cookies.clear()

    out = client.post("/auth/logout", headers={auth_config.csrf_header_name: csrf})

    assert out.status_code == 401
    assert out.json()["code"] == "authentication_required"


