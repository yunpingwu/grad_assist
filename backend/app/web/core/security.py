"""安全原语：bcrypt 密码哈希。

bcrypt 自带随机盐，但只处理前 72 字节；服务层先按字节校验密码长度，避免长密码
被静默截断。所有客户端都走服务端 session，这里只负责密码哈希。
"""

from __future__ import annotations

from functools import lru_cache

import bcrypt

BCRYPT_ROUNDS = 12
BCRYPT_MAX_PASSWORD_BYTES = 72


def password_bytes(password: str) -> bytes:
    """bcrypt 只接受 ≤72 字节；超长直接报错，绝不静默截断。"""
    raw = password.encode("utf-8")
    if len(raw) > BCRYPT_MAX_PASSWORD_BYTES:
        raise ValueError(f"密码不能超过 {BCRYPT_MAX_PASSWORD_BYTES} 字节")
    return raw


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password_bytes(password), bcrypt.gensalt(rounds=BCRYPT_ROUNDS)).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """校验密码；兼容历史长密码。

    当前注册接口会拒绝 >72 字节的密码，但 bcrypt 4 及更早版本在入库时会静默截断。
    旧账号如果当年用了长密码，升级到 bcrypt 5 后 `checkpw` 会直接拒收；这里按
    bcrypt 的历史语义，用前 72 字节再校验一次，避免老账号永久锁死。
    """
    raw = password.encode("utf-8")
    if len(raw) <= BCRYPT_MAX_PASSWORD_BYTES:
        candidates = (raw,)
    else:
        candidates = (raw[:BCRYPT_MAX_PASSWORD_BYTES],)
    try:
        return any(
            bcrypt.checkpw(candidate, password_hash.encode("utf-8"))
            for candidate in candidates
        )
    except (ValueError, TypeError):
        # 非法哈希/超长密码都按验证失败处理，不把内部异常抛给调用方
        return False


@lru_cache(maxsize=1)
def dummy_hash() -> str:
    """登录不存在的邮箱时也跑一次 verify，避免响应时间差泄露邮箱是否存在。"""
    return hash_password("dummy-password-for-timing")
