"""AuthService：注册、登录、服务端会话校验/续期/撤销。

仓储用内存假件，不连 PostgreSQL。重点钉住：session ID 只存哈希、绝对/空闲
超时、登出幂等、续期按间隔写库。
"""

from __future__ import annotations

import asyncio
import hashlib
from datetime import UTC, datetime, timedelta

import pytest

from app.engine.config import auth_config
from app.web.core import security
from app.web.exceptions.auth import (
    EmailAlreadyRegistered,
    InvalidCredentials,
    WeakPassword,
)
from app.web.services.auth import AuthService
from tests.web.fakes import FakeAuthRepository


@pytest.fixture(autouse=True)
def _fast_bcrypt(monkeypatch: pytest.MonkeyPatch) -> None:
    # 测试不验证工作因子，降到最低轮数，避免每个用例几十毫秒的哈希开销
    monkeypatch.setattr(security, "BCRYPT_ROUNDS", 4)
    security.dummy_hash.cache_clear()


def _make() -> tuple[AuthService, FakeAuthRepository]:
    repo = FakeAuthRepository()
    return AuthService(repo), repo


def _register(service: AuthService, *, email: str = "a@example.com", password: str = "password-123"):
    return asyncio.run(service.register(email=email, password=password, nickname="A"))


def test_register_normalizes_email_hashes_password_and_issues_session() -> None:
    service, repo = _make()
    result = _register(service, email="  A@Example.COM ")

    assert result.user.email == "a@example.com"
    assert result.user.password_hash.startswith("$2")
    assert result.user.password_hash != "password-123"
    assert result.session_id
    assert result.csrf_token
    assert result.expires_in > 0
    assert len(repo.sessions) == 1

    stored = repo.sessions[0]
    expected_hash = hashlib.sha256(result.session_id.encode("utf-8")).hexdigest()
    assert stored.id_hash == expected_hash
    assert result.session_id not in stored.id_hash, "库里不能出现明文 session ID"
    assert stored.user_id == result.user.id
    assert stored.csrf_token == result.csrf_token
    assert stored.absolute_expires_at > datetime.now(UTC)
    assert repo.commit_count == 1


def test_duplicate_email_rejected() -> None:
    service, _ = _make()
    _register(service)

    with pytest.raises(EmailAlreadyRegistered):
        _register(service)


def test_weak_password_rejected() -> None:
    service, _ = _make()

    with pytest.raises(WeakPassword):
        _register(service, password="short")
    with pytest.raises(WeakPassword, match="72"):
        _register(service, password="长" * 30)


def test_login_success_and_failures() -> None:
    service, repo = _make()
    registered = _register(service)

    logged_in = asyncio.run(service.login(email="A@Example.com", password="password-123"))
    assert logged_in.user.id == registered.user.id
    assert logged_in.session_id != registered.session_id
    assert len(repo.sessions) == 2

    with pytest.raises(InvalidCredentials):
        asyncio.run(service.login(email="a@example.com", password="wrong"))
    with pytest.raises(InvalidCredentials):
        asyncio.run(service.login(email="nobody@example.com", password="password-123"))


def test_authenticate_session_returns_user_and_touches_idle_expiry() -> None:
    service, repo = _make()
    issued = _register(service)
    stored = repo.sessions[0]
    stored.last_seen_at = datetime.now(UTC) - timedelta(
        seconds=auth_config.session_touch_interval_seconds + 1
    )
    before_commit = repo.commit_count

    context = asyncio.run(service.authenticate_session(issued.session_id))

    assert context is not None
    assert context.user.id == issued.user.id
    assert context.session.csrf_token == issued.csrf_token
    assert repo.commit_count == before_commit + 1, "超过续期间隔应写一次 last_seen"
    assert stored.idle_expires_at > datetime.now(UTC)


def test_authenticate_session_skips_touch_inside_interval() -> None:
    service, repo = _make()
    issued = _register(service)
    before_commit = repo.commit_count

    context = asyncio.run(service.authenticate_session(issued.session_id))

    assert context is not None
    assert repo.commit_count == before_commit, "刚登录的会话不应每个请求都写库"


def test_authenticate_session_rejects_expired_idle_and_absolute() -> None:
    service, repo = _make()
    idle_expired = _register(service)
    repo.sessions[0].idle_expires_at = datetime.now(UTC) - timedelta(seconds=1)

    absolute_expired = _register(service, email="b@example.com")
    repo.sessions[1].absolute_expires_at = datetime.now(UTC) - timedelta(seconds=1)

    assert asyncio.run(service.authenticate_session(idle_expired.session_id)) is None
    assert asyncio.run(service.authenticate_session(absolute_expired.session_id)) is None
    assert asyncio.run(service.authenticate_session("not-a-session")) is None


def test_authenticate_session_rejects_revoked_and_inactive_user() -> None:
    service, repo = _make()
    revoked = _register(service)
    repo.sessions[0].revoked_at = datetime.now(UTC)

    inactive = _register(service, email="b@example.com")
    repo.users[1].status = "disabled"

    assert asyncio.run(service.authenticate_session(revoked.session_id)) is None
    assert asyncio.run(service.authenticate_session(inactive.session_id)) is None


def test_revoke_session_is_idempotent() -> None:
    service, repo = _make()
    issued = _register(service)
    context = asyncio.run(service.authenticate_session(issued.session_id))
    assert context is not None

    asyncio.run(service.revoke_session(context.session))
    assert context.session.revoked_at is not None
    commits = repo.commit_count

    asyncio.run(service.revoke_session(context.session))
    assert repo.commit_count == commits, "重复登出不应再写库"
    assert asyncio.run(service.authenticate_session(issued.session_id)) is None


