"""身份依赖：只认 session cookie，无凭证或失效 session 一律 401。"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from typing import Annotated

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app.engine.config import auth_config
from app.web.core.dependencies import (
    get_auth_service,
    get_current_session,
    get_current_user_id,
    get_user_id,
)
from app.web.exceptions.handlers import register_exception_handlers
from app.web.models.auth import User, UserSession
from app.web.services.auth import AuthService, SessionContext
from tests.web.fakes import FakeAuthRepository


def _seed_user(repo: FakeAuthRepository, user_id: int = 7) -> None:
    now = datetime.now(UTC)
    repo.users.append(
        User(
            id=user_id,
            email="a@example.com",
            password_hash="hash",
            nickname="A",
            status="active",
            created_at=now,
            updated_at=now,
        )
    )


def _seed_session(repo: FakeAuthRepository, *, raw: str = "sid", user_id: int = 7) -> None:
    now = datetime.now(UTC)
    repo.sessions.append(
        UserSession(
            id_hash=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
            user_id=user_id,
            csrf_token="csrf-token",
            created_at=now,
            last_seen_at=now,
            idle_expires_at=now + timedelta(minutes=30),
            absolute_expires_at=now + timedelta(days=1),
        )
    )


def _build_app(repo: FakeAuthRepository) -> FastAPI:
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/who")
    async def who(user_id: Annotated[str, Depends(get_user_id)]) -> dict:
        return {"user_id": user_id}

    @app.get("/who-int")
    async def who_int(user_id: Annotated[int, Depends(get_current_user_id)]) -> dict:
        return {"user_id": user_id}

    @app.get("/who-session")
    async def who_session(context: Annotated[SessionContext, Depends(get_current_session)]) -> dict:
        return {"user_id": context.user.id, "csrf": context.session.csrf_token}

    app.dependency_overrides[get_auth_service] = lambda: AuthService(repo)
    return app


@pytest.fixture()
def repo_and_app() -> tuple[FakeAuthRepository, FastAPI]:
    repo = FakeAuthRepository()
    return repo, _build_app(repo)


def test_session_identity(repo_and_app) -> None:
    repo, app = repo_and_app
    _seed_user(repo)
    _seed_session(repo, raw="sid")

    with TestClient(app) as client:
        client.cookies.set(auth_config.session_cookie_name, "sid")
        assert client.get("/who").json() == {"user_id": "7"}
        assert client.get("/who-int").json() == {"user_id": 7}
        assert client.get("/who-session").json() == {"user_id": 7, "csrf": "csrf-token"}


def test_invalid_session_returns_401(repo_and_app) -> None:
    repo, app = repo_and_app
    _seed_user(repo)

    with TestClient(app) as client:
        client.cookies.set(auth_config.session_cookie_name, "bogus")
        resp = client.get("/who")

    assert resp.status_code == 401
    assert resp.json()["code"] == "invalid_session"


def test_no_credentials_returns_401(repo_and_app) -> None:
    _repo, app = repo_and_app
    with TestClient(app) as client:
        resp = client.get("/who")

    assert resp.status_code == 401
    assert resp.json()["code"] == "authentication_required"


def test_current_user_id_requires_session(repo_and_app) -> None:
    _repo, app = repo_and_app
    with TestClient(app) as client:
        resp = client.get("/who-int")

    assert resp.status_code == 401
    assert resp.json()["code"] == "authentication_required"
