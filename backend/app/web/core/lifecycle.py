"""认证启动配置校验：只做不变量检查，不在进程内建表。

表结构由仓库根目录 ``sql/init.sql`` 管理。应用启动只初始化 SQLAlchemy 引擎，
新环境部署前必须先执行 SQL；这样建表职责从进程启动路径里彻底移出。
"""

from __future__ import annotations

from app.engine.config import auth_config


def validate_auth_config() -> None:
    if "*" in auth_config.cors_origin_list:
        raise RuntimeError("CORS_ORIGINS 不能包含 *（allow_credentials=True 时不兼容）")
    if auth_config.cookie_samesite == "none" and not auth_config.cookie_secure:
        raise RuntimeError("AUTH_COOKIE_SAMESITE=none 时必须设置 AUTH_COOKIE_SECURE=true")

    # __Host- 前缀是浏览器强约束：Secure、Path=/、无 Domain，配错会让 cookie 被静默丢弃
    if auth_config.session_cookie_name.startswith("__Host-"):
        if not auth_config.cookie_secure:
            raise RuntimeError("__Host- 会话 cookie 必须设置 AUTH_COOKIE_SECURE=true")
        if auth_config.cookie_domain:
            raise RuntimeError("__Host- 会话 cookie 不能设置 AUTH_COOKIE_DOMAIN")
