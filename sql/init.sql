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

-- 知识库元数据：KnowledgeBase + 已入库文档明细（文件名/分块数）；
-- Milvus 只存 chunk 向量与正文，不再有任何注册表。
CREATE SCHEMA IF NOT EXISTS knowledge;

CREATE TABLE IF NOT EXISTS knowledge.knowledge_bases (
    kb_id           VARCHAR(64) PRIMARY KEY,
    owner_id        BIGINT NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    name            VARCHAR(255) NOT NULL,
    description     TEXT NOT NULL DEFAULT '',
    collection_name VARCHAR(128) NOT NULL,
    status          VARCHAR(16) NOT NULL DEFAULT 'active',
    document_count  INT NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (owner_id, name)
);

-- 已有库补列（顺序 2 建表时还没有 document_count）；init.sql 必须幂等。
ALTER TABLE knowledge.knowledge_bases
    ADD COLUMN IF NOT EXISTS document_count INT NOT NULL DEFAULT 0;

CREATE INDEX IF NOT EXISTS idx_knowledge_bases_owner_id ON knowledge.knowledge_bases (owner_id);

-- KB 文档明细：只登记成功入库的文档名/分块数；正文与向量仍以 Milvus 为准。
CREATE TABLE IF NOT EXISTS knowledge.documents (
    doc_id      VARCHAR(64) PRIMARY KEY,
    kb_id       VARCHAR(64) NOT NULL REFERENCES knowledge.knowledge_bases(kb_id) ON DELETE CASCADE,
    filename    TEXT NOT NULL,
    chunk_count INT NOT NULL DEFAULT 0,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_documents_kb_id ON knowledge.documents (kb_id);

-- KB 摄入任务：上传后的后台执行状态；只记任务级计数与错误。
CREATE TABLE IF NOT EXISTS knowledge.ingestion_tasks (
    task_id       VARCHAR(64) PRIMARY KEY,
    kb_id         VARCHAR(64) NOT NULL REFERENCES knowledge.knowledge_bases(kb_id) ON DELETE CASCADE,
    owner_id      BIGINT NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    status        VARCHAR(16) NOT NULL DEFAULT 'queued',
    stage         VARCHAR(16) NOT NULL DEFAULT 'queued',
    file_count    INT NOT NULL DEFAULT 0,
    success_count INT NOT NULL DEFAULT 0,
    failed_count  INT NOT NULL DEFAULT 0,
    error         TEXT,
    upload_dir    TEXT NOT NULL,
    work_dir      TEXT NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at   TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_ingestion_tasks_kb_id ON knowledge.ingestion_tasks (kb_id);
CREATE INDEX IF NOT EXISTS idx_ingestion_tasks_owner_id ON knowledge.ingestion_tasks (owner_id);
CREATE INDEX IF NOT EXISTS idx_ingestion_tasks_status ON knowledge.ingestion_tasks (status);
