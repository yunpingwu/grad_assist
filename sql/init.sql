-- 认证库初始化：应用启动不再建表，新环境先执行本文件。
-- 用法（仓库根目录）：
--   docker exec -i postgres-db psql -U postgres -d grad_assist < sql/init.sql
-- 或：
--   psql "$POSTGRES_URI" -f sql/init.sql
--
-- 幂等：只 CREATE IF NOT EXISTS，不 DROP、不改已有数据；旧 refresh_tokens 表不在此创建。

CREATE SCHEMA IF NOT EXISTS auth;

CREATE TABLE IF NOT EXISTS auth.users (
    id            BIGSERIAL PRIMARY KEY,
    email         VARCHAR(255) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    nickname      VARCHAR(64),
    status        VARCHAR(16) NOT NULL DEFAULT 'active',
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS auth.sessions (
    id_hash             VARCHAR(64) PRIMARY KEY,
    user_id             BIGINT NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    csrf_token          VARCHAR(64) NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    idle_expires_at     TIMESTAMPTZ NOT NULL,
    absolute_expires_at TIMESTAMPTZ NOT NULL,
    revoked_at          TIMESTAMPTZ,
    user_agent          VARCHAR(255),
    ip                  VARCHAR(64)
);

CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON auth.sessions (user_id);
