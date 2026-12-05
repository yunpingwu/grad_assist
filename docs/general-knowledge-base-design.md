# 通用知识库设计：文档摄入、切分策略、KB/Collection 划分与用户鉴权

> 状态: 设计中(未实现) · 日期: 2026-11-01
> 目标: 把现有「教材专用、PDF 专用、目录页 + 人工偏移」的摄入链路，改造成「任意文档 → 统一 IR → 策略路由 → KB 级索引」的通用知识库；同时用 PG 用户表 + 浏览器服务端 session 建立真实身份，定义 User / KnowledgeBase / Document / Collection 的划分规则，保证多用户、多主题下检索范围可控，数据可删、可重灌、可评测。

> 2026-11-02 落地进度：Phase 0.5（PG 用户表 + 浏览器 session + 后端路由鉴权 + 前端登录）**已实现**，见 `backend/app/web/` 的分层结构与 `backend/app/web/db/postgres.py`；密码用 bcrypt（自带盐），异常集中在 `app/web/exceptions/`，认证按 models / repo / services / core 分层。前端用 Pinia auth store：浏览器只有 HttpOnly session cookie，用户与 CSRF 令牌在内存；所有客户端（含评测脚本）都走 session，没有其他令牌通道。
>
> 2026-11-23 落地进度：KB 元数据（PG `knowledge.knowledge_bases` + `/knowledge-bases` CRUD）与 **Web 摄入 P0/P1 基础版**（上传、`knowledge.ingestion_tasks` 任务状态、后台执行、轮询、取消/重试、`document_count` 回写、slowapi 限流、成功任务清理、清空 KB、`kb_reconcile` 对账）**已实现**。模型/仓储/服务在 `web/models|repo|services`，engine 不读写业务表。Milvus 只存 chunk 向量，不再有任何注册表。
>
> 2026-11-29 更新：助手对话已接入 KB 单库检索——`ChatRequest.kb_id` 由 Web 校验属主并解析 `collection_name` 写入 state，首轮发送后锁定；`kb_id` 为空即简单对话。旧 `/list` 教材目录接口、`textbook_name` 对话字段与相关兼容链路已删除；旧教材 registry 只保留给离线 eval 脚本。
>
> 2026-11-29 更新：详情页需要展示已添加的文档名，新增最小版 `knowledge.documents`（`doc_id/kb_id/filename/chunk_count/时间戳`），任务结束时按 Milvus 的 doc_id 集合同步；它只是展示用元数据，正文/向量仍以 Milvus 为准。接入本表前入库的历史文档没有文件名可回溯，先以「历史文档 <doc_id>」占位，重新上传同名文件后自动更新。

---

## 1. 背景

当前摄入链路（`backend/app/engine/ingestion/`）是为「中文教材 PDF」定制的：

```
load_textbook → split_contents(切前 30 页找目录) → split(人工确认 offset + 按章切 PDF)
             → parse_to_md(逐章 MinerU) → enrich_md → split_text_and_store(按 ## + 固定字符数切块)
```

具体痛点：

| 痛点 | 现状 | 影响 |
| --- | --- | --- |
| 格式 | `load_textbook.py:22` 声称支持 `.pdf/.doc/.ppt`，下游只找 PDF（`split_contents.py:213`、`split.py:83`） | DOCX/PPT/MD/HTML 实际进不来 |
| 目录 | 固定切前 30 页找印刷目录，再人工确认页码偏移（`split_contents.py:25`、`split.py:208-210`） | 1+N 次 MinerU 调用；偏移易错；扫描件/多栏排版脆弱 |
| 切分 | 500/2000/200 字符硬编码，只认 `##`（`split_text_and_store.py:16-30`） | 结构丢失；长块超过精排模型输入；无父子块 |
| 存储 | 一个教材一个 collection，注册表主键是教材名（`retrieval/store.py:79,100`） | 跨文档检索难；collection 数量随教材线性膨胀；没有 KB 概念 |
| 下游 | 助手状态曾绑定单个 `textbook_name`（现已改为 `kb_id → collection_name`，单库） | 即使摄入通用了，检索仍然只能查一本教材 |
| 评测 | gold chunk id 依赖正文 hash（`docs/eval-dataset-schema.md:89`） | 切分一变，302 条 gold 全部失效 |

本设计要解决的是上面六件事，而不是只加几个 splitter。

---

## 2. 目标与非目标

### 2.1 目标

- 支持 PDF（数字版/扫描版）、DOCX、PPTX、MD、HTML、TXT；后续可扩展 XLSX/CSV、URL。
- 解析一次、切分多次：IR 落盘，换策略不重解析。
- 切分策略可插拔：结构切分、TOC 分段、递归、QA/表格/代码/幻灯片特化；固定窗口不再是一等策略。
- KB 级逻辑模型：用户可以有多个知识库；一个知识库可以包含多个文档；一个知识库对应一个物理 collection（当前规模）。
- 下游检索从「单教材」改为「KB + 可选文档范围」。
- 建立真实用户身份：PG 用户表 + 邮箱密码 + 浏览器服务端 session，替换旧的匿名软隔离。
- 保持现有教材链路和评测 gold 集在迁移期不被打断。

### 2.2 非目标

- 不做网页爬虫/批量同步连接器（后续）。
- 不做 GraphRAG / RAPTOR / 多模态知识图谱。
- 不做 OAuth / 邮箱验证 / 找回密码 / 企业 SSO；本期只做邮箱 + 密码 + 服务端 session。
- 不做 KB 级 ACL/共享成员；MVP 只有 owner，共享放到后续。
- 不做跨 KB 的默认检索；多 KB 联合检索放到后续。
- 不改前端 SSE 协议的既有事件语义；只新增事件。

---

## 3. 核心决策

| 决策项 | 结论 | 理由 |
| --- | --- | --- |
| 目录识别 | 通用路径删除「切 30 页 + 印刷目录 + 人工 offset」；以正文标题树为主 | 解析一次即可拿到 `text_level`/`page_idx`，不需要页码换算 |
| 印刷目录 | 保留为可选信号，`toc_segmentation` 兜底 | 正文标题弱（扫描件/无样式）时仍有价值 |
| 解析次数 | 整本解析一次；大 PDF 可分段解析后合并 IR | 省 MinerU 调用；支持重切/预览/A-B |
| 切分模型 | 「边界来源 + 尺寸控制」两维分离 | 结构切分和固定窗口不是互斥策略 |
| 兜底策略 | 递归 + overlap；固定窗口退化为递归终止分支 | 固定窗口只控尺寸、不控语义，没有独立价值 |
| KB 粒度 | 一个用户可有多个 KB；三类资料放同一个 KB | 主题隔离、检索范围可控、删除/重灌粒度合适 |
| 物理布局 | 当前一 KB 一 collection；`CollectionResolver` 隔离实现 | 规模小时简单隔离；将来可切 per-user/global |
| 控制面 | PostgreSQL 优先；Milvus 注册表作为最小实现 | 状态机、事务、配置 hash、文档生命周期 |
| chunk ID | v2 含 kb/doc/heading/content；另存 `stable_key` | 支撑评测 gold 对齐与重切 |
| 旧教材链路 | 保留 `textbook` profile，直到 gold 集迁移完成 | 避免一次性切断唯一可用摄入链路 |

---

## 4. 领域模型与知识库划分

### 4.1 四层模型

```
User (owner_id)
└── KnowledgeBase (kb_id, name, visibility, embedding_model, chunk_config, retrieval_config)
    └── Document (doc_id, title, source_type, content_hash, version, status)
        └── Chunk (chunk_id, parent_chunk_id, heading_path, block_type, page_start/end)
```

- **User**：真实账号（`auth.users.id`）；由浏览器服务端 session 鉴权，不存在匿名回退。
- **KnowledgeBase（KB）**：用户可见的分组单位，也是检索范围、权限和切分配置的最小单位。
- **Document**：一份原始文件；有稳定 `doc_id`、内容 hash、版本和摄入状态。
- **Chunk**：检索单元；带 `doc_id`、`kb_id`、标题路径、页码、父子关系。
- **Collection**：Milvus 的物理索引单位，属于实现细节，不暴露给用户。

### 4.2 划分规则

1. **一类资料 = 一个 KB。** 三个 PDF 属于同一门课/同一主题，就放进同一个 KB；不要一个 PDF 一个 KB，也不要一个 PDF 一个 collection。
2. **一个用户可以有多个 KB。** 例如「高等数学」「线性代数」「考研英语」「默认知识库」。KB 是主题边界，不是用户边界。
3. **不要把一个用户的所有资料塞进一个全局 KB。** 无关材料混在一起会稀释检索精度，删除/重灌/评测的粒度也会过粗。
4. **一个文档只属于一个 KB。** 需要复用时复制文档（同一原文、新 `doc_id`），不要在 MVP 阶段做多对多。
5. **默认 KB 降低使用成本。** 用户第一次上传且未指定 KB 时，自动创建「默认知识库」；之后可以新建、重命名、移动文档。
6. **KB 是检索范围的默认单位。** 一次对话默认查一个 KB；需要限定单本时加 `doc_ids`；跨 KB 搜索后续再做。
7. **Collection 名由 `kb_id` 确定性生成**，不暴露给前端；用户看到的是 KB 名。
8. **`owner_id` 同时写入注册表和 chunk 元数据**，检索时作为防御性过滤；即使一个 KB 一个 collection，也不省略。

### 4.3 「一个用户一个库」还是「多个库」

**推荐：一个用户多个 KB，另加一个默认 KB。**

| 方案 | 评价 |
| --- | --- |
| 一个用户一个全局 KB | 不推荐。主题混在一起，检索精度下降；删一本资料会影响整个库；无法按课程配置不同切分/检索参数 |
| 一个用户多个 KB（推荐） | 主题隔离；检索范围可控；删除/重灌/评测粒度合适；默认 KB 兜底低摩擦上传 |
| 一个 PDF 一个 KB | 不推荐。collection 数量爆炸；跨 PDF 检索要 fan-out；用户心智负担高 |

典型场景：

```
用户 A
├── 高等数学      ← 3 个 PDF（教材 + 习题 + 讲义），1 个 collection
├── 线性代数      ← 2 个 PDF，1 个 collection
├── 考研英语      ← 1 个 DOCX + 1 个 MD，1 个 collection
└── 默认知识库    ← 零散上传，1 个 collection
```

检索时：

- 打开「高等数学」会话 → 只查该 KB 的 collection，3 个 PDF 都参与。
- 想只查教材 → 加 `doc_ids=[教材 doc_id]`。
- 想跨课程搜索 → 后续提供显式「全部资料」范围，fan-out 后 RRF 合并，不作为默认。

### 4.4 逻辑 KB 与物理 Collection

先厘清 Milvus 的层级：

```
Milvus 实例
└── Database（命名空间）
    └── Collection（schema + 索引 + load 单元，类似表）
        └── Partition（数据管理/查询裁剪；单 collection 最多 1,024 个）
            └── Segment（内部存储单元）
```

**Milvus 的 database 不是产品里的「知识库」**：database 是命名空间，collection 才是 schema、索引、加载和检索的单位。产品 KB 映射到哪一层是实现选择，不是概念等价。

**MVP 采用「一 KB 一 collection」**：`kb_<sha1(kb_id)[:16]>`。用户不是 collection 的维度，`owner_id` 只是行内标量字段。

为什么不是「collection 对应用户」：

- 产品语义上 KB 才是检索范围。一个用户有多个 KB（高数/线代/英语），collection 对应用户会让所有 KB 共享一套 schema/索引，只能靠 `kb_id` 过滤区分。
- 一 KB 一 collection 可以按 KB 独立配置 embedding 模型/维度/索引参数；一用户一 collection 做不到（同一 collection 只能有一套 schema/维度）。
- 删 KB 可以直接 drop collection；一用户一 collection 只能 delete-by-`kb_id`。
- 代价是 collection 数量 = 用户 × KB；当前规模（数十~数百）远低于默认上限，可以接受。
- 缺点与应对：collection 数量随「用户 × KB」增长，超过阈值再换布局；跨 KB 检索需要 fan-out，MVP 不做默认跨 KB；每个 collection 的索引要 load 到内存，用配额和按活跃度 load/release 控制。

Milvus 官方的多租户策略与默认上限（以 Milvus 3.0 文档为准）：

| 策略 | 租户映射 | 默认上限 | 隔离 | 跨租户检索 | schema 灵活性 | RBAC |
| --- | --- | --- | --- | --- | --- | --- |
| Database-level | 一租户一 database | 64（`maxDatabaseNum` 可调） | 物理 | 不支持 | 高 | 支持 |
| Collection-level | 一租户/一 KB 一 collection | 65,536（`maxCollectionNum` 可调） | 物理 | 不支持 | 中 | 支持 |
| Partition-level | 一 collection 内多 partition | 1,024/collection | 物理 | 支持 | 低 | 不支持 |
| Partition key-level | 全局 collection + partition key | 百万级 | 物理+逻辑 | 支持 | 低 | 不支持 |

注意 collection 容量不是简单的「collection 个数」：`maxGeneralCapacity` 默认 65,536，按 `sum(shards × partitions)` 计算；每个 collection 的 shard/partition 越多，能容纳的 collection 越少。此外每个 collection 的索引要加载到内存，几千个 collection 同时 load 不现实，需要按活跃度 load/release（collection-level 支持冷热数据管理）。

**升级路径**（逻辑模型不变，只换 `CollectionResolver` 实现）：

| 阶段 | 物理布局 | 租户映射 | 适用 | 代价 |
| --- | --- | --- | --- | --- |
| MVP | 1 DB，1 KB = 1 collection | 用户是 `owner_id` 标量 | 单部署、KB 数十~数百 | collection 数 = 用户×KB；跨 KB 检索 fan-out |
| Growth | 1 DB，1 user = 1 collection，`kb_id` 过滤 | collection = 用户 | 用户多、每用户 KB 少；所有 KB 共享 embedding/schema | 无 per-KB 索引配置；删 KB 靠 delete-by-`kb_id`；跨 KB 检索简单 |
| Enterprise | 一租户一 DB，1 KB = 1 collection | database = 租户，collection = KB | 强隔离、租户数 ≤ 数十（默认 64 DB，可调） | 运维/连接管理复杂；database 数量上限 |
| Hyperscale | 1 global collection + partition key | partition key = `owner_id`/`kb_id` | 百万级租户；同 schema | 隔离弱；无 RBAC；partition key isolation 仅 HNSW；需评估分区上限 |

`CollectionResolver` 是唯一允许知道物理布局的地方：

```python
class CollectionRef(NamedTuple):
    name: str
    expr: str  # 该物理布局下必须附加的过滤条件


class CollectionResolver(Protocol):
    def resolve(self, scope: RetrievalScope) -> list[CollectionRef]:
        """把 logical scope（kb_id / doc_ids）解析成物理 collection + 过滤表达式。"""
```

摄入、检索、删除都只调用 resolver，不直接调用 `deterministic_collection_name`。这样从 per-KB 切到 per-user/global 时，业务代码不用改。

#### 4.4.1 MVP 已确认布局：一个 database，collection 按 KB

- 所有用户的 KB 共用一个 Milvus database（如 `grad_assist`，由 `MILVUS_DB_NAME` 配置），**不按用户拆 database**。
- 一个 KB 一个 collection；一个用户可以有多个 collection（多个 KB）。
- **检索面是 collection**：`kb_id → collection` 由注册表/resolver 解析，检索只在一个 collection 内进行，默认不做跨 collection 扫描。
- 客户端只传 `kb_id`，不传 collection 名；服务端先校验 `kb.owner_id == current_user`，再拿 collection 名，防止越权。
- `owner_id` / `kb_id` 仍写入每行 chunk，作为审计与未来物理布局变化的防御性字段；per-KB collection 下不需要额外 filter，但保留。
- 旧教材 `tb_<hash>` collection 与新 `kb_<hash>` collection 共存于同一个 database；legacy 适配器按 `textbook_name` 映射。
- 跨用户检索禁止；跨 KB 检索后续用显式 fan-out + RRF，不作为默认。
- collection 按需 load/release：不要启动时 load 全部；首次检索 load，长期不活跃 release（或定时任务）。Milvus collection-level 支持冷热数据管理。
- collection 数量监控：默认 `maxCollectionNum=65,536`，容量按 `sum(shards × partitions)` 计；每个 KB 保持 1 shard + 默认 partition，避免无谓放大。

生命周期：

| 操作 | 动作 |
| --- | --- |
| 创建 KB | 注册表插入 `creating` → `create_collection` → 建索引 → load → `active`；失败标记 `failed`，可重试/清理 |
| 上传文档 | 只动该 KB 的 collection；按 `doc_id` 删旧行、写新行 |
| 删除文档 | `delete(doc_id == ...)` + registry 更新；不 drop collection |
| 删除 KB | drop collection + registry 软删；清理缓存/会话引用 |
| 重切 | 同一 collection 内 delete + insert；不 drop collection |
| 重灌整库 | drop + recreate collection，再逐文档重跑 |
| 列出 KB | 只查注册表，不遍历 Milvus collections |
| 对账 | 定期比较 `registry.collection_name` 与 `has_collection`，处理漂移 |

检索入口示意：

```python
def search_knowledge_base(user_id: int, kb_id: str, query: str) -> list[Hit]:
    kb = registry.get_kb(kb_id)
    if kb.owner_id != user_id:
        raise PermissionError("KB 不属于当前用户")
    ref = resolver.resolve(kb_id)          # 只在这一层知道物理布局
    ensure_loaded(ref.name)                # 懒加载 + LRU release
    return milvus.hybrid_search(ref.name, query, expr=ref.expr)
```

### 4.5 注册表

**推荐 PostgreSQL 作为控制面**（当前 PG 只用于 checkpoint，新增一个 `knowledge` schema 即可）。Milvus 只做数据面。

> 实现口径（2026-11-29）：已建最小版 `knowledge.documents`，只存展示所需的 `doc_id / kb_id / filename / chunk_count / 时间戳`；没有单文档删除/重解析/预览等生命周期操作。下面的完整 documents 设计仍作为后续文档级能力的参考。

`auth.users` 见 4.7；建表顺序是先 `auth` schema，再 `knowledge` schema。

```sql
CREATE SCHEMA IF NOT EXISTS knowledge;

CREATE TABLE knowledge.knowledge_bases (
  kb_id            VARCHAR(64) PRIMARY KEY,
  owner_id         BIGINT NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  name             VARCHAR(255) NOT NULL,
  description      TEXT,
  visibility       VARCHAR(16) NOT NULL DEFAULT 'private',  -- private / shared / public
  embedding_model  VARCHAR(128) NOT NULL,
  embedding_dim    INT NOT NULL,
  chunk_config     JSONB NOT NULL,
  retrieval_config JSONB,
  collection_name  VARCHAR(128) NOT NULL,
  status           VARCHAR(16) NOT NULL DEFAULT 'active',
  created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (owner_id, name)
);

CREATE TABLE knowledge.documents (
  doc_id             VARCHAR(64) PRIMARY KEY,
  kb_id              VARCHAR(64) NOT NULL REFERENCES knowledge.knowledge_bases(kb_id) ON DELETE CASCADE,
  owner_id           BIGINT NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  title              VARCHAR(512) NOT NULL,
  source_type        VARCHAR(32) NOT NULL,
  source_uri         TEXT NOT NULL,
  content_hash       VARCHAR(64) NOT NULL,
  parse_hash         VARCHAR(64),
  chunk_config_hash  VARCHAR(64),
  strategy           VARCHAR(32),
  parser_name        VARCHAR(64),
  parser_version     VARCHAR(32),
  status             VARCHAR(16) NOT NULL,  -- pending/parsing/parsed/chunking/chunked/indexing/indexed/failed
  chunk_count        INT NOT NULL DEFAULT 0,
  error              TEXT,
  doc_version        INT NOT NULL DEFAULT 1,
  created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (kb_id, content_hash)
);
```

最小改动版本可以继续用 Milvus 集合做注册表（`kb_registry` + `document_registry`），但会缺少事务和状态机便利性。**本项目已按 PG 实现**（`backend/app/web/models/knowledge.py`），Milvus 只存 chunk 向量，不建任何注册表。

### 4.6 隔离、共享与配额

- **隔离**：`owner_id` 写入 KB、document、chunk；检索入口先用 session 解出的 `current_user.id` 校验 KB 属主，再进 collection。不存在匿名回退。
- **共享**：MVP 全部私有。后续加 `visibility` + `kb_members` 表；共享 KB 仍是一个 collection，检索过滤条件变成「owner 或 member」。
- **配额**：每用户 KB 数、每 KB 文档数、每 KB chunk 数设置软硬上限；删除 KB 时 drop collection，删除文档时按 `doc_id` 删行。
- **移动文档**：跨 KB 移动 = 目标 KB 复制 + 源 KB 删除；chunk ID 因 `kb_id` 变化而重算，不做原地改挂。

### 4.7 用户与鉴权（本期新增）

#### 4.7.1 为什么现在做

- 旧实现依赖可伪造的请求头做软隔离，不能作为 KB 属主依据；现在所有身份都来自服务端 session。
- KB 模型需要真实 `owner_id`：`knowledge_bases.owner_id` 外键到用户表，才能做属主校验、配额和删除级联。
- PG 已经在栈里（checkpoint），新增 `auth` schema 成本低。

#### 4.7.2 最小范围

- 邮箱 + 密码注册/登录；`GET /auth/session`、`GET /auth/me`。
- **所有客户端走服务端 session**：cookie 只放不透明 session ID，服务端存 SHA-256；登出、封禁、改密可立即撤销。
- 所有 `/assistant/*`、`/textbook/*`、`/kb/*` 路由都要求 session；CLI/评测脚本通过 httpx cookie jar 登录。
- 不做邮箱验证、找回密码、OAuth、SSO、角色/ACL；共享 KB 后续。

#### 4.7.3 表

```sql
CREATE SCHEMA IF NOT EXISTS auth;

CREATE TABLE auth.users (
  id            BIGSERIAL PRIMARY KEY,
  email         VARCHAR(255) NOT NULL,
  password_hash VARCHAR(255) NOT NULL,
  nickname      VARCHAR(64),
  status        VARCHAR(16) NOT NULL DEFAULT 'active',
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (email)
);

CREATE TABLE auth.sessions (
  id_hash             CHAR(64) PRIMARY KEY,       -- sha256(raw session id)
  user_id             BIGINT NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  csrf_token          VARCHAR(64) NOT NULL,       -- 会话内同步令牌
  created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
  last_seen_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
  idle_expires_at     TIMESTAMPTZ NOT NULL,
  absolute_expires_at TIMESTAMPTZ NOT NULL,
  revoked_at          TIMESTAMPTZ,
  user_agent          VARCHAR(255),
  ip                  VARCHAR(64)
);

CREATE INDEX idx_sessions_user_id ON auth.sessions(user_id);
```

- email 统一小写存储/查询。
- `password_hash` 用 bcrypt（自带随机盐），不存明文；密码最短 8 位、最长 72 字节（bcrypt 上限，service 层显式拒绝，绝不静默截断）。登录校验对 bcrypt 4 时代被静默截断的旧长密码保留一次「前 72 字节」兼容校验，避免老账号升级后锁死；新注册仍拒绝超长密码。
- session ID 用 `secrets.token_urlsafe(32)`，只存 SHA-256；CSRF 令牌用 `secrets.token_urlsafe(32)`，与会话一起撤销。
- 空闲超时（默认 2 小时）与绝对超时（默认 30 天）分开；`last_seen_at` 只在超过续期间隔时更新，避免每请求写库。
- 过期/撤销的 session 行需要定时清理（例如 `absolute_expires_at < now() - interval '7 days'`）；当前没有调度器，先靠运维脚本，后续再接定时任务。
- 旧 `auth.refresh_tokens` 不再使用；确认无数据后手工删除，启动时不要自动 DROP。
- 从旧的短期令牌 + refresh 方案迁移时，浏览器用户需要重新登录；旧令牌链路已从运行时删除。
- 表结构由仓库根目录 `sql/init.sql` 管理（幂等 `CREATE TABLE IF NOT EXISTS`）；应用启动不再建表，只初始化 SQLAlchemy 引擎。新环境先执行 SQL，后续再迁移到 Alembic。

#### 4.7.4 会话与 CSRF

- 浏览器 cookie：默认 `gradassist_sid`，固定 `Path=/`、`HttpOnly`；`Secure`/`SameSite` 由 `AUTH_COOKIE_*` 配置。生产建议用 `__Host-gradassist_sid`（要求 Secure、Path=/、无 Domain），启动时校验。
- session 配置：`AUTH_SESSION_IDLE_MINUTES`、`AUTH_SESSION_ABSOLUTE_DAYS`、`AUTH_SESSION_TOUCH_INTERVAL_SECONDS`、`AUTH_SESSION_COOKIE_NAME`。
- 401 只表示 session 缺失/过期/撤销；不返回 `WWW-Authenticate` 挑战；属主不匹配返回 403。
- CSRF 用**同步令牌**，不是 cookie 双提交：登录/注册/`GET /auth/session` 响应体返回 `csrf_token`，前端存内存；所有需要会话的写请求（登出、业务 POST/PUT/PATCH/DELETE、SSE 发起）带 `X-CSRF-Token`，服务端和 session 里的值做常量时间比较。令牌不落 cookie，避免子域 cookie 注入。
- 没有第二套身份入口：session 失效直接 401，不回退到任何请求头。

#### 4.7.5 FastAPI 接入

```python
async def get_current_session(
    request: Request,
    service: Annotated[AuthService, Depends(get_auth_service)],
) -> SessionContext:
    session_id = request.cookies.get(auth_config.session_cookie_name)
    if not session_id:
        raise AuthenticationRequired()

    context = await service.authenticate_session(session_id)
    if context is None:
        raise InvalidSession()

    await service.release_read_transaction()
    return context
```

- `get_current_user` / `get_current_user_id` / `get_user_id` 都从 `get_current_session` 派生。
- 认证查询结束后调用 `release_read_transaction()` 提交只读事务：SSE 可能持续几分钟，不能让一个已认证请求一直占着 SQLAlchemy 连接；`expire_on_commit=False` 保证提交后仍能同步读 `User` 属性。
- `thread_id = f"{user.id}:{chat_session_id}"`；注意认证 session 与聊天 session 命名区分，不要复用 `session_id` 变量名。

#### 4.7.6 前端（已实现）

- 登录/注册页 + Pinia auth store：浏览器不保存任何 token；session ID 只存在 HttpOnly cookie，CSRF 令牌与用户信息在内存。
- 页面刷新时调 `GET /auth/session` 恢复用户与 CSRF；失败视为未登录。
- axios 与 SSE 都不再带 `Authorization`；`http.ts` 自动带 cookie，并为写请求注入 `X-CSRF-Token`。
- SSE 用 `fetchWithSession`（`frontend/src/api/http.ts`）：`credentials: include`，401 直接跳登录，不再刷新重试。
- 路由守卫：除 `/login` 外统一检查登录态；未登录跳 `/login?redirect=...`。
- 前后端建议同源部署（Nginx 托管前端并反代 `/auth`、`/assistant`、`/textbook`）。不同子域也可工作：session cookie 只发给 API 域名，浏览器带 `credentials` 自动携带，CSRF 令牌走响应体，不需要前端读 cookie；但 CORS 必须允许前端 origin。跨站（不同 eTLD+1）需 `SameSite=None` + `Secure`。`AUTH_COOKIE_DOMAIN` 只在多个子域需要共享同一会话时设置，且不能与 `__Host-` 前缀同时使用。
- 前端不再发送任何可伪造的身份头；旧匿名数据如需保留，需要单独做一次性认领。

#### 4.7.7 CORS / 安全

- CORS 已收紧为 `CORS_ORIGINS` 白名单（逗号分隔）+ `allow_credentials=True`；启动时拒绝 `*`（与 credentials 不兼容）以及 `SameSite=None` 却没有 `Secure` 的组合。注意 CORS 只约束浏览器，不能替代接口鉴权。
- 生产必须 HTTPS 且 `AUTH_COOKIE_SECURE=true`；登录限流；登录失败不区分「邮箱不存在/密码错」；密码哈希不入日志。
- 浏览器令牌存储：只有 HttpOnly session cookie（DB 存 SHA-256）；没有任何 token 进入 JS。
- CSRF 覆盖所有需要会话的写接口，包括业务 POST/PUT/PATCH/DELETE 和 SSE 的发起请求；GET 必须保持无副作用。
- 登录/注册没有会话可绑定 CSRF，改为校验浏览器 `Origin` 必须在 `CORS_ORIGINS` 白名单内（无 Origin 的非浏览器客户端放行），防登录 CSRF；后续可再加 `Sec-Fetch-Site`。
- BFF/session 不消除 XSS：攻击者仍可借当前页面发请求；仍需 CSP、输出转义和依赖扫描。

##### BFF 符合性

- 浏览器边界符合 BFF 形态：浏览器只拿 HttpOnly session cookie，服务端保存会话并校验用户状态；业务请求同源发往 FastAPI，FastAPI 兼任 BFF 与资源服务，浏览器不解码任何 token。
- 不是 OAuth BFF 的完整规范场景：当前是自有邮箱密码认证，没有外部 authorization server / authorization code + PKCE；如果接 OIDC，BFF 应作为 confidential client 完成 code 交换并只把 session cookie 给浏览器。
- 生产 cookie 必须 `Secure` + `HttpOnly` + `SameSite=Strict` + `Path=/` + 无 Domain，推荐 `__Host-` 前缀；开发默认 `Secure=false` / `SameSite=lax` 只是本地例外。
- 没有额外的机器令牌通道；CLI/评测也通过登录建立自己的 session。

#### 4.7.8 与 Java 网关的关系

`docs/java-gateway-design.md` 规划了 Java 网关承接账号。本期 Python 只做服务端 session，把 `get_current_user` 作为唯一身份接缝；网关落地后如果引入内部令牌，只用于网关到 Python 的内网调用，浏览器仍然只持有 session cookie。

不要让 Python 和网关同时做两套独立的浏览器登录态。KB 的 `owner_id` 不变，只换身份来源。

#### 4.7.9 迁移

- 新用户注册后拥有自己的 KB；旧匿名数据没有账号归属。
- 选项：
  1. 旧数据保留只读/隐藏，不做自动认领；
  2. 提供一次性「恢复码认领」：登录后粘贴旧 UUID，把旧 thread/textbook 归到新账号。
- 上线前必须明确选择 1 或 2；不保留匿名入口。

#### 4.7.10 代码组织

```
app/web/
  api/                   # 路由层：auth / assistant / ingest，只做 HTTP 映射
  services/              # 业务层：auth / assistant / ingest
  repo/                  # 数据访问层：auth（AuthRepository）
  models/                # ORM 模型：auth（User / RefreshToken / Base）
  schemas/
    requests/            # 请求模型：auth.py + chat.py
    responses/           # 响应模型：auth.py
  core/                  # security.py（bcrypt）、dependencies.py、lifecycle.py
  utils/                 # sse.py：SSE 帧编码
  exceptions/            # base.py / auth.py / handlers.py
  main.py
```

- 数据库模型、请求模型、响应模型分文件存放；DB model 不混进 HTTP schema。
- 异常只抛 `AppError` 子类，路由不写 try/except；全局 handler 统一状态码/错误码。
- 数据访问集中在 `repo/`，业务规则与事务边界在 `services/`；路由只依赖 `services`（认证依赖 `core/dependencies.py`）。

---

## 5. 摄入流水线

### 5.1 全景

```
Source（上传/目录/URL）
  → 类型探测（扩展名 + magic + 轻量嗅探）
  → Parser 路由（MinerU / DOCX / PPTX / MD / HTML / TXT）
  → ParsedDocument IR（blocks + heading_tree + assets + quality）
  → StructureAnalyzer（原生 outline / 正文标题 / 目录提示 / 质量门）
  → StrategyRouter（显式配置 > heading > toc_segmentation > recursive；特化类型单独路由）
  → CompositeChunker（结构切 → 超长递归细分 → 过小合并 → 上下文头 → 父子）
  → Enricher（图片简介 / 表格摘要 / 代码说明，可选）
  → Indexer（按 doc_id 删旧块 → 批量 embedding → 写入）
  → Registry（状态、parse_hash、chunk_config_hash）
```

核心原则：**解析一次，切分多次**。IR 落对象存储（MinIO/本地），state 里只放路径和 hash。

### 5.2 各步骤职责

| 步骤 | 输入 | 输出 | 职责 |
| --- | --- | --- | --- |
| Source 摄入 | 文件/目录/URL | `Source` + 原文 + `doc_id` | 原文不可变落盘、算 hash、去重、挂 KB |
| 类型探测 | 原始字节 | `source_type` + 候选 parser + 风险标记 | 决定用什么解析 |
| Parser 路由 | 原始字节 + 类型 | 块序列 + 资源文件 | 把任意格式变成统一块 |
| IR | 块序列 + 资源 | `ParsedDocument` | 解析与切分的契约 |
| StructureAnalyzer | IR | 标题树 + 置信度 + 路由信号 | 判断结构可不可信 |
| StrategyRouter | IR + 信号 + 配置 | `ChunkPlan` | 决定怎么切 |
| CompositeChunker | IR + `ChunkPlan` | `list[Chunk]` | 执行切分 |
| Enricher | block/chunk + 资源 | 增强文本/元数据 | 补检索有用信息（可选） |
| Indexer | `list[Chunk]` | Milvus 行 + 父块存储 | 写入并保证可删可重灌 |
| Registry | 全过程状态 | KB/document 记录 | 回答「现在是什么状态」 |

#### Source 摄入

- `doc_id = sha1(kb_id + source_uri)[:16]`，`content_hash = sha1(原文)`。
- 原文存 `raw/{kb_id}/{doc_id}/...`，不可变；解析产物存 `artifacts/{kb_id}/{doc_id}/{parse_hash}/...`。
- 同一 `(kb_id, content_hash)` 已存在且 `indexed` → 直接返回已有文档，不新建 document（唯一约束冲突在应用层先查后插，不靠数据库报错）；同一 `source_uri` 内容变化 → 新 `doc_version`，重摄入。
- 上传接口一次可以收多个文件，但每个文件独立建 document、独立状态、独立重试；一个失败不影响其他。

#### 类型探测

- 扩展名 + magic bytes + 轻量嗅探：PDF 是否有文本层、是否加密、页数；DOCX 是否合法 zip；HTML 编码。
- 输出 `source_type`、`parser_candidates`、`flags`（`scanned` / `encrypted` / `too_large` / `unsupported`）。
- 真正的解析质量（文本覆盖率、OCR 是否启用）由 IR 的 `quality` 给出，反过来影响路由。

#### Parser 路由

| 格式 | 主 parser | 回退/说明 |
| --- | --- | --- |
| PDF | MinerU（VLM） | 数字版可先用 `pypdf` 抽文本层做快速路径；扫描件走 MinerU OCR；超大 PDF 分段解析后合并 IR |
| DOCX | `python-docx` / `mammoth` | 保留 Heading 样式；无样式时用字号/加粗聚类 |
| PPTX | `python-pptx` | 一页一个 slide，标题占位符作为 heading |
| MD | Markdown 解析 | `#` 层级直接建树 |
| HTML | `trafilatura` / BeautifulSoup | 先去导航/页脚，再取 `h1-h6` |
| TXT | 纯文本 | 无结构，直接递归 |

所有 parser 实现同一接口：

```python
class Parser(Protocol):
    name: str
    version: str
    def parse(self, source: Source, ctx: ParseContext) -> ParsedDocument: ...
```

解析产物（`content_list.json`、`full.md`、图片目录）落盘，记录 `parser_name/version`。解析失败时按候选 parser 顺序重试；重试仍失败则 document 状态 `failed`，保留错误信息。

#### ParsedDocument IR

```python
@dataclass
class Block:
    block_id: str
    type: Literal["title", "paragraph", "list", "table", "image", "code", "equation", "qa"]
    text: str
    level: int | None                 # title 的层级；其它为 None
    page_idx: int | None
    bbox: tuple[float, float, float, float] | None
    parent_id: str | None
    asset_refs: list[str]             # 图片/表格资源 id
    meta: dict


@dataclass
class ParsedDocument:
    doc_id: str
    kb_id: str
    title: str
    source_type: str
    blocks: list[Block]
    heading_tree: HeadingNode
    assets: dict[str, Asset]          # 图片本地路径 / MinIO URL / 表格 HTML
    quality: ParseQuality             # text_coverage / ocr_used / heading_count / table_count / warnings
    structure_hints: StructureHints   # 原生 outline / 印刷目录条目 / 页码提示
    parser: ParserInfo
```

原则：

- **不要只存渲染后的 Markdown**。Markdown 会丢块类型、bbox、表格结构，后面无法回绑图片或按页引用。
- **保留页码和 bbox**。引用、定位、前端高亮都要用。
- **IR 落盘，不进 LangGraph checkpoint**。一份 300 页 PDF 的 IR 可能几 MB，塞进 PG checkpoint 会膨胀。
- **IR schema 版本化**。字段语义变化时旧产物仍可识别。

#### StructureAnalyzer

按可靠性从高到低收集结构信号：

1. **原生 outline**：PDF `reader.outline`、DOCX Heading 样式、PPTX 标题占位符、MD/HTML `h1-h6`。
2. **正文标题块**：MinerU `content_list.json` 的 `text_level` + `page_idx`；无 `text_level` 时用字号/加粗/编号模式聚类。
3. **印刷目录页**：只在正文标题弱时使用，作为 `toc_segmentation` 的输入；不再作为必经步骤。
4. **LLM 兜底**：以上信号都不足时，抽样让 LLM 判断标题层级（可选，成本可控）。

产出：

```python
@dataclass
class StructureReport:
    heading_tree: HeadingNode
    heading_confidence: float          # 0~1
    heading_count: int
    max_depth: int
    section_token_distribution: dict   # p50 / p90 / max
    paragraph_ratio: float
    qa_ratio: float
    table_ratio: float
    code_ratio: float
    toc_match_rate: float              # 印刷目录与正文标题的模糊匹配率；无目录时为 0
    ocr_used: bool
    text_coverage: float
    warnings: list[str]
```

质量门：

- 标题数 ≥ 3、层级 ≥ 2、章节大小分布合理（不是 90% 都超长，也不是全是单行）。
- 标题文本不能像正文句子（长度、标点、是否以句号结尾）。
- 文本覆盖率过低 → 先换 parser/OCR，不要硬切。
- 印刷目录与正文标题树交叉校验；对不上只记 warning，不阻塞。

#### StrategyRouter

```python
def route(doc: ParsedDocument, report: StructureReport, cfg: ChunkConfig) -> ChunkPlan:
    if cfg.strategy != "auto":
        return ChunkPlan(strategy=cfg.strategy, params=cfg, reasons=["explicit"])
    if report.heading_confidence >= cfg.heading_threshold:
        return ChunkPlan(strategy="heading", params=cfg, reasons=["heading_tree"])
    if report.qa_ratio >= cfg.qa_threshold:
        return ChunkPlan(strategy="qa", params=cfg, reasons=["qa_ratio"])
    if report.table_ratio >= cfg.table_threshold:
        return ChunkPlan(strategy="table", params=cfg, reasons=["table_ratio"])
    if report.heading_confidence < cfg.heading_threshold and report.toc_match_rate >= cfg.toc_threshold:
        return ChunkPlan(strategy="toc_segmentation", params=cfg, reasons=["toc_fallback"])
    return ChunkPlan(strategy="recursive", params=cfg, reasons=["no_structure"])
```

`ChunkConfig` 提供 `heading_threshold / qa_threshold / table_threshold / toc_threshold` 等阈值。`ChunkPlan` 必须带 `reasons` 和 `confidence`，写日志/SSE。低置信度时支持预览前 N 个 chunk，让用户切换策略后再正式入库；用户确认后不要静默改变策略。

#### CompositeChunker

```python
def chunk(doc: ParsedDocument, plan: ChunkPlan) -> list[Chunk]:
    sections = split_by_heading_tree(doc, plan.heading_levels)
    chunks = []
    for sec in sections:
        pieces = refine_by_tokens(sec, plan.max_tokens, plan.overlap)   # 递归细分
        pieces = merge_small(pieces, plan.min_tokens, plan.max_tokens)  # 合并碎片
        for p in pieces:
            chunks.append(make_chunk(p, sec.heading_path, plan))
    return assign_parents(chunks, plan.parent_child, plan.parent_max_tokens)
```

规则：

1. **不跨 section**。结构边界是语义边界。
2. **超长细分用递归**：段落 → 句子 → 标点 → 字符；中文分隔符优先 `\n\n`、`\n`、`。！？；`。
3. **过小合并**：同一 heading path 下相邻小块合并，上限 `max_tokens`。
4. **特殊块保护**：表格、代码、公式不中间切；超长表格按行组切并重复表头；代码按函数/类切或整块保留。
5. **图片不变量**：图标记和 URL 元数据必须同块；overlap 区重复的资产只归属第一个块。
6. **上下文头**：`embed_text = " > ".join(heading_path) + "\n" + body`；`raw_text` 单独存。
7. **父子**：parent = section（或 2×max 内的子树），child = 切分块；`parent_chunk_id` 关联。
8. **确定性**：同样 IR + 同样配置 → 同样 chunk 和 ID。

`max_tokens` 用 BGE-M3 tokenizer 计数，不用字符估算。默认建议：child 300–500 token，parent 1000–1500 token，overlap 10–15% 且只在 section 内部。

#### Enricher（可选）

- 图片简介：视觉模型生成一句话，块级处理，进入 `full_captioned` 等价物。
- 表格摘要：表格 HTML 保留给生成，摘要用于 embedding。
- 代码说明：自然语言说明，提升「问代码」召回。
- 上下文头：标题路径零成本；LLM contextual retrieval 有成本，按 KB 开关。
- 所有增强按 `content_hash` 缓存；失败降级，不阻断；外部内容仍走 `wrap_untrusted`。

#### Indexer

1. 按 `doc_id` 删除旧行（重灌/重切）。
2. 批量 embedding（dense + sparse），单批失败只重试该批。
3. 写入 Milvus（chunk 行）；父块写 PG/对象存储；`flush`。
4. 更新 document 状态为 `indexed`。
5. 失败时保留 `failed` + 错误信息，重试从该文档开始，不影响同 KB 其他文档。

#### Registry

状态机：

```
pending → parsing → parsed → chunking → chunked → indexing → indexed
                    ↘ failed ↗（可重试）
```

幂等判据：

| content_hash | parse_hash | chunk_config_hash | 动作 |
| --- | --- | --- | --- |
| 相同 | 相同 | 相同 | 跳过 |
| 变化 | — | — | 重解析 + 重切 + 重索引 |
| 相同 | 变化（parser/版本） | 相同 | 重解析；IR 变化则重切 |
| 相同 | 相同 | 变化（策略/参数） | 重切 + 重索引，不重解析 |
| 相同 | 相同 | 相同但状态非 indexed | 从失败点重试 |

只有 Indexer `flush` 成功后才写 `indexed`。注册表是事实源，不能先写成功再写数据。

### 5.3 删除原有目录识别逻辑

**旧链路**：

```
cut_toc_pages(前 30 页) → MinerU(目录页) → 正则抓第X章/页码 → get_pre_offset(content_list)
→ ask_offset 人工确认 → split_chapter(按章切 PDF) → MinerU(每章各解析一次)
```

**新链路**：

```
MinerU(整本一次) → content_list.json(text_level + page_idx) → StructureAnalyzer
→ heading tree → CompositeChunker
```

删除清单（通用路径）：

- `cut_toc_pages`、`get_pre_offset`、`split_chapter` 不再参与通用摄入。
- `ask_offset` 人工确认中断从通用路径移除。
- `toc.py` 的印刷目录解析保留为可选 `toc_segmentation` 信号，不作为必经步骤；正则按文档类型/语言注册，不再只认「第X章」。

替代方案：

- **正文标题树为主**：`text_level`、Heading 样式、font-size 聚类。
- **印刷目录只做提示**：与正文标题对账；正文标题弱且目录可靠时走 `toc_segmentation`。
- **页面对齐用模糊标题匹配**：归一化目录标题，在正文按顺序搜索，要求页码单调递增；匹配率高才用，低则降级递归或人工确认。不要再用「印刷页码 + 固定 offset」。

迁移期：

- 旧教材链路保留为 `textbook` profile（feature flag `ingestion.profile=legacy|generic`）。
- 新通用路径不依赖目录识别；等教材 gold 集迁移、通用路径验证通过后，再删除旧代码。
- 不在同一个 commit 里既删旧链路又上新链路，避免无法回滚。

### 5.4 切分策略表

| 边界来源 | 触发条件 | 产出 | 备注 |
| --- | --- | --- | --- |
| `heading` | 原生 outline 或正文标题树置信度高 | 按标题树切 section | 主策略；超长 section 再递归细分 |
| `toc_segmentation` | 正文标题弱、印刷目录可解析、模糊匹配率高 | 按目录条目分页段，再递归细分 | 目录只当提示；匹配失败降级 |
| `qa` | QA 模式占比高 | 一问一答一块 | 习题集/FAQ/Excel QA |
| `table` | 表格占比高 | 表格级/行组块，重复表头 | XLSX/CSV 后续 |
| `slide` | PPTX | 一页一块，备注可并入 | 标题作为 heading |
| `code` | 代码文件 | 按函数/类切 | AST 或缩进 |
| `recursive` | 无结构或结构置信度低 | 递归 + overlap | 唯一兜底 |
| `fixed` | 不暴露给用户 | 字符硬切 + overlap | 仅作为递归终止分支/评测基线 |

**尺寸控制始终是递归**：结构切分只决定边界，超长 section 仍由递归细分。固定窗口不是独立策略，只是递归的 `separators` 最后一项。

---

## 6. 存储与检索

### 6.1 Milvus schema v2

```python
fields = [
    FieldSchema("id", VARCHAR, is_primary=True, max_length=256),
    FieldSchema("text", VARCHAR, max_length=65535),
    FieldSchema("embedding", FLOAT_VECTOR, dim=1024),
    FieldSchema("sparse_embedding", SPARSE_FLOAT_VECTOR),
    FieldSchema("owner_id", INT64),
    FieldSchema("kb_id", VARCHAR, max_length=64),
    FieldSchema("doc_id", VARCHAR, max_length=64),
    FieldSchema("doc_title", VARCHAR, max_length=512),
    FieldSchema("source_type", VARCHAR, max_length=32),
    FieldSchema("heading_path", VARCHAR, max_length=1024),
    FieldSchema("chapter", VARCHAR, max_length=255),      # 兼容旧检索/展示
    FieldSchema("section", VARCHAR, max_length=255),
    FieldSchema("page_start", INT64),
    FieldSchema("page_end", INT64),
    FieldSchema("block_type", VARCHAR, max_length=20),
    FieldSchema("parent_chunk_id", VARCHAR, max_length=256),
    FieldSchema("chunk_index", INT64),
    FieldSchema("total_chunks", INT64),
    FieldSchema("content_hash", VARCHAR, max_length=64),
    FieldSchema("metadata_json", VARCHAR, max_length=65535),
    FieldSchema("created_at", VARCHAR, max_length=32),
]
```

索引：dense（COSINE，HNSW/IVF_FLAT）、sparse（IP，SPARSE_INVERTED_INDEX）、`block_type`/`doc_id`/`kb_id` 标量索引（按查询需要）。

### 6.2 Chunk ID v2

```
v2_kb_{kb_key}_doc_{doc_key}_sec_{heading_key}_blk_{type}_{idx:04d}_{content_hash}
stable_key = sha1(kb_id | doc_id | heading_path | block_type | normalized_text)[:16]
```

- `content_hash` 保证正文不变时 ID 稳定。
- `stable_key` 不含 `chunk_index`，用于评测 gold 在「重切但正文未变」时对齐。
- 切换策略/参数会改变边界和 `idx`，但 `stable_key` 不变；评测加载器优先用 `stable_key` 映射。
- 旧教材 collection 的 ID 保持不变；新 KB 使用 v2。

### 6.3 检索范围与下游改造

助手状态：

```python
# 旧
textbook_name: str
# 新
kb_id: str
doc_ids: list[str] | None      # 可选：限定单本/多本
heading_path: list[str] | None # 可选：章节限定
```

调用链：

- `search_textbook` → `search_knowledge_base(kb_id, query, doc_ids=None, …)`。
- `get_collection_by_name(textbook_name)` → `CollectionResolver.resolve(kb_id)`。
- `list_chapters(textbook_name)` → `list_documents(kb_id)` / `get_outline(doc_id)`。
- `query_section_codes` 改为按 `parent_chunk_id` 或 `(doc_id, heading_path)` 补拉代码块。
- 引用格式：`[doc_title｜heading_path｜p.page_start]`，不再只有教材名/章节。
- 旧教材通过兼容适配器映射：`textbook_name` → legacy collection；新 KB 走 resolver。

### 6.4 索引、删除与父块

- 批量 embedding（BGE-M3），单批失败重试；写入后 `flush`。
- 重灌：按 `doc_id` 删除旧行，再写新行；删除后重插的可见性/compaction 需要实测（必要时用 upsert 或短暂等待）。
- 删文档：`delete(collection, filter='doc_id == "..."')` + registry 更新；删 KB：drop collection + cascade。
- 父块：child 入 Milvus，parent 入 PG/对象存储；检索命中 child 后按 `parent_chunk_id` 取 parent 去重。若 MVP 不做父子，parent 字段可空。

---

## 7. 关键不变量与风险

1. **评测 gold ID 稳定**：迁移期给教材钉住 `chunker_version`；新通用 KB 用 `stable_key` 对齐；不要悄悄改旧教材切分，否则 302 条 gold 全部失效。
2. **精排截断**：默认 `bge-reranker-large` 输入上限 512 token（`config/settings.py:141`），当前 2000 字符块在精排时会被截断。child 块应控制在 300–500 token，或换 `bge-reranker-v2-m3`（8k）。
3. **中文 token 计数**：用 BGE-M3 tokenizer（`ml/embedding.py:66` 的 `max_length=8192`），不要按 `chars/4` 估算。
4. **资产不变量**：图片标记 + URL 元数据同块；代码/表格不中间切；overlap 重复资产只归属第一个块。
5. **overlap 成本**：10–15% 且只在 section 内部；跨 section 重叠会把两章内容混在一起，也会增加重复召回。
6. **IR 不进 checkpoint**：state 只放路径/hash；否则 PG checkpoint 膨胀。
7. **Milvus 删除可见性**：delete → insert 的窗口、compaction、upsert 语义要实测；重灌不能留下孤儿行。
8. **安全**：文档内容一律视为不可信；检索结果进模型前仍走 `wrap_untrusted`；身份只认服务端 session，不存在匿名回退。
9. **collection 数量**：per-KB collection 在 MVP 可行；用户/KB 上千时切 per-user/global，`CollectionResolver` 是唯一改动点。
10. **策略确定性**：自动路由必须可复现；LLM 切分/语义切分不作为默认，避免 chunk ID 不可复现。

---

## 8. 迁移计划

| 阶段 | 交付物 | 退出标准 | 回滚 |
| --- | --- | --- | --- |
| Phase 0 | IR 定义 + Parser 协议 + 从现有 `full_captioned.md` 适配 heading tree；不改行为 | IR 能完整表达现有教材结构；单测覆盖 | 无行为变化 |
| Phase 0.5 | 用户表 + 服务端 session + 前端登录 + 路由鉴权；`get_user_id` 替换为 `get_current_user`（可与 Phase 0/1 并行） | 注册/登录/会话恢复可用；无凭证的受保护路由返回 401 | 回滚旧认证代码 |
| Phase 1 | `heading`/`recursive`/`qa` chunker + Router；MD/TXT/DOCX 支持；v2 元数据/ID | 三份非 PDF 文档可摄入；现有教材走 legacy profile 不变 | feature flag 关闭新路径 |
| Phase 2 | PDF 整本解析 + 正文标题树；通用路径移除 TOC/offset/HITL；`toc_segmentation` 可选 | 扫描版/数字版 PDF 均可在无人工确认下完成摄入；教材 gold 不受影响 | 保留 legacy profile；旧代码不删 |
| Phase 3 | KB 模型 + CollectionResolver + PG 注册表；新 KB 用 per-KB collection | 三 PDF 同 KB 可跨文档检索；删文档/重灌正确 | 双读旧 `textbook_registry` |
| Phase 4 | 父子块、上下文头、表格/代码特化、图片增强；ragas A/B | 检索指标不低于现有基线；成本可控 | 按 KB 关闭增强 |

Phase 2 的删除顺序：先用 feature flag 让通用路径不依赖目录识别 → 验证 → 再把 `textbook` profile 从默认切走 → 最后删除 `cut_toc_pages`/`get_pre_offset`/`ask_offset`。不要先删代码再补新路径。

---

## 9. 测试与评测

### 9.1 单测

- 鉴权：密码哈希/校验、session 过期/撤销/空闲续期、CSRF、未登录 401。
- 属主：用户 A 不能访问用户 B 的 KB/文档/会话；`thread_id` 使用账号 id 后旧匿名线程不串号。
- 类型探测：扩展名伪装、无文本层 PDF、加密 PDF。
- StructureAnalyzer：标题树构建、跨页合并、页眉页脚过滤、置信度门。
- StrategyRouter：每条分支 + 显式覆盖 + 低置信度。
- CompositeChunker：尺寸边界、overlap、小段合并、表格/代码/图片不变量、中文标点。
- ID：同内容稳定、正文变化变 ID、`stable_key` 跨重切稳定。
- 幂等矩阵：content/parse/chunk_config 三种 hash 的组合。

### 9.2 固定测试语料

- 带原生书签的 PDF。
- 无书签、有正文标题的 PDF。
- 扫描版 PDF（无文本层）。
- 带 Heading 样式的 DOCX。
- PPTX（一页一主题）。
- Markdown / HTML。
- 纯文本/OCR 噪声文本。
- 习题集（QA 模式）。

### 9.3 评测

- 复用 `backend/eval/rag/`（ragas Context Precision/Recall + Faithfulness/Answer Relevancy）。
- A/B：`heading` vs `recursive` vs `parent_child`；固定窗口只做基线。
- 指标：recall@k、context precision/recall、faithfulness、chunk 尺寸分布、摄入耗时、MinerU/LLM 成本。
- 回归：旧教材 gold 集在 legacy profile 下必须逐条通过。

---

## 10. 开放问题

1. auth 的最终归属：Python 自建 session 保留，还是网关落地后上移？浏览器登录态只能有一套。
2. ~~令牌存哪里~~：已落地服务端 session + HttpOnly cookie，所有客户端都走 session。
3. 旧匿名数据（无账号归属的 thread/textbook）是否提供一次性认领，还是直接放弃。
4. 是否允许不同 KB 使用不同 embedding 模型？如果允许，per-KB collection 是硬要求。
5. per-KB collection 的数量阈值是多少？需要压测 Milvus 多 collection 的加载/内存开销。
6. 跨 KB 检索的产品形态：显式选择多个 KB，还是「全部资料」范围？合并策略用 RRF 还是 rerank。
7. DOCX/PPTX 解析用原生库还是 MarkItDown/Docling？需要中文样张 A/B。
8. 共享 KB 的权限模型（owner/member/public）何时引入。
9. 是否保留印刷目录的前端展示；如果保留，从 heading tree 生成还是继续解析目录页。
10. 父块存 PG 还是 Milvus 非索引行；查询延迟和一致性取舍。

---

## 附录 A：API 草案

以下 `/kb`、`/assistant`、`/textbook` 路由都要求浏览器 session cookie。

```
POST   /auth/register                        注册并建立浏览器会话
POST   /auth/login                           登录并建立浏览器会话（响应不含 token）
GET    /auth/session                         当前会话：用户 + CSRF + 剩余时间
GET    /auth/csrf                            当前会话的 CSRF 令牌
POST   /auth/logout                          撤销当前 session 并清 cookie
GET    /auth/me                              当前用户

POST   /kb                                  创建知识库
GET    /kb                                  列出当前用户的知识库
PATCH  /kb/{kb_id}                          重命名/改配置
DELETE /kb/{kb_id}                          删除知识库（drop collection）

POST   /kb/{kb_id}/documents                上传一个或多个文档
GET    /kb/{kb_id}/documents                列出文档与状态
DELETE /kb/{kb_id}/documents/{doc_id}       删除文档（按 doc_id 删行）
POST   /kb/{kb_id}/documents/{doc_id}/rechunk   只重切（IR 不变）
POST   /kb/{kb_id}/documents/{doc_id}/reparse   重解析（原文不变）
GET    /kb/{kb_id}/documents/{doc_id}/outline   文档标题树
GET    /kb/{kb_id}/documents/{doc_id}/preview   预览前 N 个 chunk
```

SSE 事件：

- 现有：`message` / `toc` / `ask_offset` / `info` / `done` / `error`。
- 新增：`structure`（检测到的标题树/置信度）、`chunk_preview`（低置信度预览）、`index`（写入进度）。
- 通用路径不再发送 `ask_offset`；`toc` 事件保留，但内容来自 heading tree。

## 附录 B：接口草案

```python
class Source(NamedTuple):
    owner_id: int
    kb_id: str
    doc_id: str
    source_uri: str
    filename: str
    content_hash: str


class Parser(Protocol):
    name: str
    version: str
    def parse(self, source: Source, ctx: ParseContext) -> ParsedDocument: ...


class Chunker(Protocol):
    name: str
    def chunk(self, doc: ParsedDocument, plan: ChunkPlan) -> list[Chunk]: ...


@dataclass
class ChunkPlan:
    strategy: str
    max_tokens: int
    min_tokens: int
    overlap: int
    heading_levels: list[int] | None
    parent_child: bool
    parent_max_tokens: int | None
    reasons: list[str]
    confidence: float


@dataclass
class Chunk:
    chunk_id: str
    stable_key: str
    owner_id: int
    kb_id: str
    doc_id: str
    doc_title: str
    text: str              # 干净正文，供生成/回显
    embed_text: str        # 标题路径 + 正文，供 embedding
    heading_path: list[str]
    page_start: int | None
    page_end: int | None
    block_type: str
    parent_chunk_id: str | None
    chunk_index: int
    total_chunks: int
    content_hash: str
    images: list[dict]
    codes: list[dict]
    meta: dict
```
