"""安全原语：bcrypt 加盐校验与 72 字节上限。"""

import bcrypt
import pytest

from app.web.core.security import dummy_hash, hash_password, verify_password


def test_bcrypt_hash_is_salted_and_verifiable() -> None:
    first = hash_password("secret-123")
    second = hash_password("secret-123")

    assert first != "secret-123"
    assert first.startswith("$2")
    assert first != second, "同一密码两次哈希应因随机盐不同而不同"
    assert verify_password("secret-123", first) is True
    assert verify_password("secret-123", second) is True
    assert verify_password("wrong-password", first) is False


def test_password_over_72_bytes_rejected_not_truncated() -> None:
    too_long = "长" * 30  # UTF-8 下 90 字节，超过 bcrypt 上限

    with pytest.raises(ValueError, match="72"):
        hash_password(too_long)
    assert verify_password(too_long, hash_password("short")) is False


def test_verify_password_accepts_legacy_truncated_long_password() -> None:
    """bcrypt 4 会把长密码静默截到 72 字节；升级后旧哈希仍应能登录。"""
    legacy_password = "长" * 30
    legacy_hash = bcrypt.hashpw(
        legacy_password.encode("utf-8")[:72], bcrypt.gensalt(rounds=4)
    ).decode("utf-8")

    assert verify_password(legacy_password, legacy_hash) is True


def test_dummy_hash_is_cached() -> None:
    assert dummy_hash() == dummy_hash()
    assert verify_password("dummy-password-for-timing", dummy_hash()) is True
