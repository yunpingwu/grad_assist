# 通用知识库摄入与切分策略调研

> 状态：调研稿 + 第一阶段落地记录（2026-11-22）
> 关联：`docs/general-knowledge-base-design.md`（IR / StrategyRouter / CompositeChunker / KB 的详细设计）
> 范围：不限教材的通用文档摄入；重点回答「目录、标题、固定、语义等切分策略如何选、如何路由、如何评测」。
> 证据口径：标注【实证】【厂商】【社区】【工程】；厂商自评与学术评测分开看，社区小样本结论只当信号。

---

## 0.1 落地快照（2026-11-22，后续对话从这里接）

> 这一节是**现状**，不是规划；第 1–11 节保留调研与原始方案，个别段落仍提
> `structure` / `route` 节点，已被实际实现合并，读方案时以本节为准。

### 已完成

- **破坏性替换完成**：旧 `load_textbook → split_contents → split → parse_to_md → enrich_md → split_text_and_store`
  已删除；旧教材专用 web 上传/解析路由（`/textbook/upload`、`/textbook/resolve`）也一并移除。旧教材
  `GET /textbook/list` 后端路由仍在，但新前端已不再调用；检索切换后随旧链路一并删除。旧数据/兼容性
  按约定不处理。
- **当前图**（`backend/app/engine/ingestion/pipeline/graph.py`）：

  ```
  START → prepare → Send(格式) → md/txt/pdf/docx/pptx/html/unknown（并行，逐文件写 ir.json）
        → finalize → chunk → enrich → index → END
  ```

  - 节点名就是 `source_type`；没有 `PARSERS` 注册表，路由靠 `Send`。
  - `build_ingestion_graph(stop_after=...)` 支持 `finalize / chunk / enrich / index`，
    开发期测试只跑前缀；`tests/engine/ingestion/test_graph.py` 有一条 `stop_after="index"`
    的全链路用例（fake embedding + fake Milvus）。
  - `enrich` 当前是**确定性透传**：校验 index 依赖的字段（`chunk_id/doc_id/text/embed_text`、
    chunk_id 不重复），统计块类型/图片数写 `enrich_manifest.json`；视觉/文本模型增强后续原地替换。
  - **摄入图没有 registry 节点**：摄入结束后只返回 index 结果；成功入库的文档由 Web 层在任务
    结束时登记到 `knowledge.documents`（仅文件名/分块数），KB 的 `document_count` 也由 Web
    上传流程维护。`kb_id` 是硬前置：探针跑 `index` 必须传 `--kb-id`，缺省直接失败，
    不做上传目录 hash 之类的兜底。
- **KB 元数据（2026-11-23，顺序 2；2026-11-29 补文档展示）**：
  - `sql/init.sql` 新增 `knowledge.knowledge_bases`（owner/name/collection/status/document_count）
    与最小版 `knowledge.documents`（doc_id/kb_id/filename/chunk_count/时间戳）；后者只供详情页
    展示，正文与向量仍以 Milvus 为准。
  - 模型/仓储/服务分别在 `web/models/knowledge.py`、`web/repo/knowledge.py`、
    `web/services/ingest/knowledge.py`：面向用户的业务表归 Web 领域，engine 不读写；auth 与 knowledge
    共享 `web/models/base.py` 的同一份 metadata，跨 schema 外键才能解析。
  - `/knowledge-bases` CRUD，按 `auth.users.id` 隔离；别人的 kb_id 统一 404；响应只给
    `document_count`，不暴露物理 collection 名。创建 KB 时由 kb_id 确定性生成 collection 名
    （`kb_<sha1(kb_id)[:16]>`），首次摄入按需建集合。
  - `document_count` 的写入方是 Web 上传流程（上传接口 Stage 4 接）：调用摄入图后按成功文档数
    更新；当前 CLI 探针只写 Milvus，不改 PG。
  - 前端 `stores/knowledge.ts` 是纯 API 驱动：只显示 PG KB，不保留旧教材映射、localStorage 或匿名
    回退；KB 对话与会话绑定等检索侧切换后再接入。
  - 旧上传/进度页（`/ingest`、`/progress`）、`api/textbook.ts` 及只服务它们的组件已删除；
    新前端只剩登录、KB 首页/详情与旧的 `/chat`（等检索切换后改造）。
- **Web 摄入工作流（P0，2026-11-23）**：
  - 上传：`POST /knowledge-bases/{kb_id}/documents`（multipart `files`），落盘到
    `backend/uploads/{owner_id}/{kb_id}/{task_id}/{files,work}`；限制由 `KnowledgeSettings`
    （文件数 50 / 单文件 200MB / 总 500MB）控制；另有软配额：每用户 20 个 KB、每 KB 200 份文档。
  - 任务：`knowledge.ingestion_tasks` 记录 task_id/status/stage/file_count/success_count/
    failed_count/error/时间戳；`web/services/ingest/tasks.py` 用 `asyncio.create_task` 后台跑
    `build_ingestion_graph`，用 `astream(stream_mode="values")` 推进解析→切分→增强→索引阶段。
  - 状态/取消/重试：`GET /tasks`、`GET /tasks/{task_id}`、`POST .../cancel`、`POST .../retry`；
    同一 KB 有 queued/running 任务时拒绝新上传；启动时把残留 queued/running 任务标 failed。
  - `document_count` 在任务结束后按 Milvus 里去重后的 doc_id 数回写（重传/覆盖不重复计数）；
    同一时刻把 doc_id 集合与当前任务解析出的文件名同步到 `knowledge.documents`，
    `GET /knowledge-bases/{kb_id}/documents` 供前端详情页展示。
  - 前端详情页启用「添加资料」，上传后轮询任务，显示阶段/成功失败计数/错误，可取消/重试。
- **P1 基础版（2026-11-23）**：
  - 限流：slowapi（`web/core/rate_limit.py`），key 优先 session ID 哈希、未登录回退 IP；
    登录/注册 10/min、上传 5/min、其它写接口 60/min；429 统一 `{detail, code}` + `Retry-After`。
    默认 `memory://` 只对单进程有效，多 worker 需改 `RATE_LIMIT_STORAGE_URI=redis://...`。
  - 请求体：HTTP 中间件预检 `Content-Length`（默认 550MB），chunked 请求仍需网关兜底。
  - 清理：成功任务自动删自身 task 目录；删 KB / 清空 KB 删整个 `uploads/{owner}/{kb}`；
    失败/部分成功/取消任务保留文件供重试（暂无按时间的 GC）。
  - 清空 KB：`POST /knowledge-bases/{kb_id}/clear`，删任务、重置 `document_count`、drop collection、
    删上传产物；前端详情页「清空内容」入口。
  - 对账：`tools.kb_reconcile` 报告并可选清理「PG 已删但 Milvus/磁盘还在」的孤儿
    collection 与上传目录（`--drop --delete-files`）。
- **图片与表格（2026-11-25，2026-11-29 表格资产化）**：
  - 表格 chunk 正文前加 `【表: 表注】`（无表注用 `【表】`），`chunker_version` 升到 2；
  - 完整表格 JSON（text/raw_html/表注/行列数）在 index 前统一上传 MinIO：
    `kb/{kb_id}/{doc_id}/tables/{table_id}.json`；Milvus `text` 只写 `【表: 表注】` +
    `table_id` 引用，metadata 只存 `table_id/object_key/caption/format/n_rows/n_cols`；
  - Web 新增受保护的 `/kb-tables/{kb_id}/{doc_id}/{table_id}` 路由；表格上传失败会让该文档索引失败，
    避免 Milvus 指向不存在的对象；删除/清空 KB 时统一清理 `kb/{kb_id}/` 下的图片与表格；
  - 图片在 index 前上传 MinIO（`kb/{kb_id}/{doc_id}/images/{sha16}.ext`），metadata 只存
    `image_id/object_key/filename/mime/description`，不存直读 URL；Web 新增受保护的
    `/kb-images/{kb_id}/{doc_id}/{filename}` 路由；
  - Markdown/HTML/DOCX 内联图统一成 `【图: 图注】`，保证图标记与 asset 元数据同 chunk；
  - 检索侧 `retrieval/images.py` 只负责拼可复制的根相对 Markdown 路径，新 KB 检索尚未接入。
- **统一 IR**（`backend/app/engine/ingestion/ir/document.py`）：`ParsedDocument / Block / Asset / HeadingNode /
  DocumentBuilder`。`DocumentBuilder.build()` 负责确定性 block id、标题树、parent、代码/表格/图片/公式
  不变量校验；`ir.json` 原子落盘，parser 之间不共享内存对象。
- **格式 parser**（`backend/app/engine/ingestion/nodes/parsers/`）：
  - `md.py`（markdown-it）、`txt.py`、`html.py`（trafilatura 正文 + lxml XPath；
    trafilatura 压平表格/图片时回退原始 HTML）、`docx.py`（python-docx，按 body 顺序）、
    `pptx.py`（python-pptx，含备注）、`pdf.py`（MinerU）、`unknown.py`（逐文件失败并带后缀）。
  - 每个 parser 都把一批文件解析成同构 IR；单个文件失败只影响该文件，`finalize` 汇总 `ok/partial/failed`。
- **PDF / MinerU**：
  - 客户端抽到 `backend/app/engine/ingestion/utils/mineru.py`（上传、轮询、下载、zip-slip 防护、幂等跳过、
    50 文件分批、重试）；PDF parser 不再关心教材/章节。
  - 大文件在**上传 MinerU 前**用 pypdf 切分：单包上限 200 页 / 200 MB（十进制），递归切；
    单页仍超 200 MB 才报错。解析完成后按 part 的页码偏移合并回整本 IR，`meta.split_parts` /
    `meta.mineru_parts` 留痕。
  - MinerU 产物名是 `<uuid>_content_list.json`（还可能有 `_content_list_v2.json`），旧代码的
    `content_list.json` 精确匹配是本次 PDF 全失败的直接原因；现在 glob `*_content_list.json`，
    V2-only 时报明确错误。
  - `content_list` 字段差异已适配：`code` 用 `code_body`；`chart` 按图片处理；caption 是字符串化列表
    （`"[]"` / `"['表1.1']"`）；`header/footer/page_number/ref_text` 过滤。
  - 标题层级做了归一化（`第X章/篇/附录/参考文献`→1，`1.1`→2，`1.1.1`→3，单 `1.`/`(1)`→4，`一、`→2），
    避免 MinerU 的 `text_level` 把每个小标题都当一级。
- **切分**（`backend/app/engine/ingestion/nodes/chunk.py`）：
  - 没有独立 `structure` / `route` 节点，策略选择收进 chunk（Option A）。
  - 当前策略只有 `heading` / `recursive`：标题数 ≥ 2 走 heading，否则 recursive；`heading_depth=2`，
    更深标题保留正文但不切边界。
  - 默认 `ChunkConfig(max_tokens=400, min_tokens=100, overlap_tokens=0, strategy="auto")`；
    token 计数用本地 BGE-M3 tokenizer（`tokens.py`），加载失败时回退 `ceil(字符数 × 0.7)` 并告警。
  - 图片、公式并入文本 buffer（`【图: 说明】`）；代码/表格原子；同一 heading 下文本先合并，
    再做「同父 section 的过小相邻文本」贪心合并，合并后 heading 提升到父级并记 `merged_sections`。
  - 每份文档落 `chunks.jsonl` + `chunk_manifest.json`；chunk id 为
    `ch_<sha1(doc_id,index,strategy,max_tokens,heading_path,block_type,text)[:16]>`，正文变则 id 变。
- **索引**（`backend/app/engine/ingestion/nodes/index.py`）：
  - 读 `chunks.jsonl`（优先 `enriched_chunk_paths`），64 条一批 `agenerate_embeddings`
    （dense + sparse），写 Milvus；不把正文塞进 LangGraph state。
  - 每个 doc 先 `delete_by_expr('doc_id == "..."')` 再插，保证重灌幂等；结束 `flush`。
  - `_slim_metadata` 去掉 `table.raw_html`，超限时只保留策略/来源/parser/图片/代码/合并标题等白名单。
  - 每个 KB 一个 collection `kb_<sha1(kb_id)[:16]>`（`knowledge_collection_name_for_kb`），
    同一 KB 的**所有文件共用一个 collection**，不再按教材名 / 文件类型拆；`prepare` 从 `kb_id`
    解析，没有绑定 KB 时 index 直接失败。
  - 通用 schema `knowledge_chunks`：`id,text,embedding,sparse_embedding,doc_id,source_type,block_type,
    heading_path,chunk_index,total_chunks,page_start,page_end,parent_chunk_id,metadata_json`。
- **调试探针**：`backend/tools/parse_graph_dump.py <upload_dir> --work-dir ... [--kb-id ...] --stage finalize|chunk|enrich|index`；
  `index` 必须带 `--kb-id`，打印 IR / chunk / enrich / index 摘要与 `status` / collection / kb_id / work_dir。
- **测试**：`cd backend && uv run pytest` 当前 **358 passed, 1 deselected**；`uv run ruff check .` 通过；
  前端 `npm run build`（vue-tsc + Vite）通过。

### 真实 PDF 试切结果（未写 Milvus）

用已经下载好的 MinerU 产物重建 IR 再切分（未调用真实 embedding / 未索引）：

| 教材 | 规模 | IR | chunks | 中位字符 | <100 字符 |
| --- | --- | ---: | ---: | ---: | ---: |
| 数据库系统概论 | 500 页 / 209.5 MB（切 3 包） | 6013 blocks / 855 titles | 1479 | 285 | 362 |
| 计算机组成原理 | 372 页 / 63.2 MB（切 2 包） | 4749 blocks / 660 titles | 966 | 492 | 65 |

仍偏小的块主要是代码、表格与前置页；正文块已明显变大。`max_tokens=400` 对应约 500–570 汉字
（本地 BGE-M3 实测 0.69–0.80 token/汉字），是向 reranker 512 token 上限对齐的刻意选择；
若下游换更大窗口 reranker，再按评测调大。

### 真实小批量入库验证（2026-11-23）

**Web 上传链路**（真实 session cookie + CSRF，轮询任务）：

- 1 个 md 上传 → 任务 `succeeded`，`document_count=1`，Milvus 里 6 个 chunk；
- md + 损坏 docx → 任务 `partial`（成功 1 / 失败 1），错误摘要带文件名，`document_count=1`；
  调用 `/retry` 后重新排队，结果仍为 partial；
- 上传后立即 `/cancel` → 任务 `cancelled`，`document_count=0`；
- 上传 `.exe` → 400 `unsupported_file_type`；
- 插入一条 running 任务后调用 `recover_interrupted_tasks()` → 任务变 `failed`，错误为
  “服务重启中断，请重试”；
- 删除 KB 后 PG 归零、Milvus collection 被 drop，Milvus 里只剩旧教材 `textbook_registry`。

**P1 验证**：

- 连续 11 次错误登录：前 10 次 401，第 11/12 次 429，返回
  `{"detail":"请求过于频繁，请稍后再试","code":"rate_limit_exceeded"}`；
- 成功任务后 `document_count=1`，`uploads/{owner}/{kb}` 已清空；
- `/clear` 返回 204，`document_count=0`、任务列表为空、collection 被 drop、上传目录不存在；
- `tools.kb_reconcile` 对模拟的孤儿 collection/目录：dry-run 正确报告，`--drop --delete-files`
  后 Milvus/磁盘均清理干净。

**CLI 探针**（同一份 md，`--stage index --kb-id <KB_ID>`）仍可单独验证解析/切分/索引；
Milvus schema 14 个字段与 `index.py` 的 `_row()` 一一对应，dense 1024 + sparse 均写入。

- **踩坑**：`doc_id` 原先只哈希相对上传目录的路径，同一文件灌进第二个 KB 会撞同一 doc_id；
  已改为 `sha1(kb_id + 相对路径)`，并在 `test_document.py` 钉住「不同 KB → 不同 doc_id」。

### 明确未做 / 已知坑

- 没有结构分析 / 策略路由 / 父子块 / overlap / 语义切分；`heading` 与 `recursive` 已够第一阶段验证。
- 检索侧仍读旧 `textbook_registry`（按 textbook_name），新 `kb_*` collection 还没接进查询链路；
  KB 对话、会话绑定 KB 留给检索切换。
- 任务在进程内跑（`asyncio.create_task`），没有队列；重启会把 queued/running 标 failed，用户可重试。
  多 worker / 多实例部署需要任务队列；失败/部分成功/取消任务的目录会保留，暂无按时间的 GC。
- 文档没有单文档删除/预览；详情页只展示已入库文件名与分块数，移除全部资料仍用「清空 KB」。
- 限流默认 `memory://`，只对单进程有效；多 worker 要换 Redis。请求体只预检
  `Content-Length`，chunked 请求需要网关兜底。
- 没有 KB 状态机（active/indexing/failed）与删除对账的自动定时任务；对账靠
  `tools.kb_reconcile` 手动执行。
- `document_count` 每次任务结束后分批 query Milvus 的 doc_id 去重；KB 很大时要换增量计数或专用计数表。
- 文档 `docs/general-knowledge-base-design.md` 的 KB/version/IR 部分仍可作目标设计，但节点名与流程
  以本节为准；旧 `docs/image-caption-design.md`、`docs/image-chunk-offset-mismatch.md` 的说明未复核。
- 前端只保留新 KB 逻辑：没有旧教材映射、localStorage 或匿名回退；旧 `/list` 后端路由仍在，
  但新前端不再调用，检索切换后删除。

### 推荐后续顺序

1. ~~让摄入图完整可跑并真实小批量写 Milvus。~~ **已完成（2026-11-23）**。
2. ~~加 KB 元数据（PG 表 + `/knowledge-bases` CRUD，按 `auth.users.id` 隔离）。~~
   **已完成（2026-11-23）**：存 `knowledge_bases`（含 `document_count`）；2026-11-29 补最小版
   `knowledge.documents` 供详情页展示文件名/分块数，仍无单文档生命周期操作。
3. ~~Web 摄入 P0：上传、任务状态、后台执行、`document_count`、取消/重试、前端上传/进度。~~
   **已完成（2026-11-23）**，见「Web 摄入工作流」。
4. ~~P1 基础：限流、请求体预检、成功/KB 删除清理、清空 KB、对账工具。~~ **已完成（2026-11-23）**。
5. 剩余运维：任务队列/多进程、失败任务目录保留期 GC、KB 状态机、`document_count` 增量计数。
6. 检索侧从 `textbook_name` 切到 `collection + doc_id/kb_id` 过滤；把聊天/会话绑定到 KB，补一条
   真实问答回归。
7. 再按第 2–5 节逐步接入 structure-aware 路由、父子块与评测（先固定 `heading/recursive` 做基线）。

---

## 0. 结论摘要

1. **通用化的难点不在 splitter，而在两件事**：统一解析契约（`ParsedDocument` IR）和检索范围模型（KB / document / version / chunk）。只加几个切分器，仍然会停留在「PDF + 教材名 + 单 collection」。
2. **切分不是一个策略，而是三层决策**：
   - **边界来源**：原生 outline、正文标题树、印刷目录、版式、QA、表格、幻灯片、代码、无结构。
   - **尺寸控制**：递归 + token 预算；`fixed` 只是递归的最后一级，不是独立兜底。
   - **组装方式**：父子块、标题路径、类型化块（表格/代码/图）、overlap。
3. **默认路由**：显式配置 > 格式特化（slide/code/QA 主导）> 正文标题树 > 印刷目录（校验/兜底）> 递归 > 固定（仅终止级/评测基线）。
4. **语义切分、LLM 切分不作为默认**：证据不一致、成本高、边界不可复现；更便宜的收益来自「切对结构边界 + 标题路径 + 父子扩展 + 精排」。
5. **两个关键数字**（本地实测/模型限制）：
   - 本地 BGE-M3 tokenizer 在教材样本文本上约 **0.69–0.80 token/汉字**；512 token ≈ 640–740 汉字；当前 2000 字符 ≈ 1400–1600 token，是 `bge-reranker-large` 512 上限的 2–3 倍。
   - child 建议 **300–400 token**（≈430–570 汉字），parent 1000–1500 token；overlap 从 0–10% 起测，不默认 15%。
6. **建议的落地顺序**：先做 `prepare`（上传目录枚举 + 后缀分组）+ LangGraph 并行格式 parser + `ParsedDocument` IR，再做 StructureAnalyzer / StrategyRouter，再做 CompositeChunker，最后 Enricher / Indexer / Registry 与 KB/version 层。每一步都能独立测试。

---

## 1. 背景与现状

当前摄入链路（`backend/app/engine/ingestion/`）是教材专用：

```
load_textbook → split_contents（切前 30 页找目录）
             → split（人工确认 offset + 按章切 PDF）
             → parse_to_md（逐章 MinerU）
             → enrich_md（图片/代码简介）
             → split_text_and_store（按 ## + 固定字符数切块）
```

关键耦合点：

| 位置 | 现在的假设 | 通用化要改 |
| --- | --- | --- |
| `nodes/load_textbook.py:22`、`nodes/split_contents.py:213`、`nodes/split.py:83` | 只认 PDF；上层声称支持 doc/ppt，下游只找 PDF | Parser 路由 + 统一 IR |
| `nodes/split_contents.py:25`、`nodes/split.py:208-210` | 切前 30 页找印刷目录；人工确认页码 offset | 原生 outline / 正文标题树优先；印刷目录只做可选信号 |
| `nodes/parse_to_md.py:33` | 按章切 PDF 后逐章 MinerU | 整本解析一次；大 PDF 按 `page_ranges` 分段后合并 IR |
| `nodes/split_text_and_store.py:16-30` | 只认 `##`；500/2000/200 字符；按字符硬切 | 结构边界 + token 预算 + 递归细分 |
| `nodes/split_text_and_store.py:95` | 按 `chapter` 合并小块，可能跨 section | 按 heading path 合并，不跨 section、不跨块类型 |
| `retrieval/store.py:100` | 教材名 → 独立 collection | KB → collection；doc_id/version_id 过滤 |
| `chunk_id.py:34` | chunk ID 含 textbook_name | KB/doc/version/heading/content 的 v2 ID + stable_key |
| `state.py` | `textbook_name`、`offsets` | `kb_id`、`doc_id`、`ir_uri`、`chunk_plan`、版本状态 |

两个硬绑定：

- **摄入侧**：PDF / 印刷目录 / `##` / 字符数。
- **检索侧**：`textbook_name` / `chapter` / `section` / 单教材 collection。

只改摄入，新文档进得来但查不了；只改检索，没有可检索的通用 chunk。`docs/general-knowledge-base-design.md` 的 IR + Parser/Chunker 节点契约 + KB 模型正是解这两个绑定。

---

## 2. 切分策略谱系与证据

### 2.1 谱系

| 策略 | 机制 | 适用 | 主要成本/失败模式 |
| --- | --- | --- | --- |
| 固定窗口 | 按字符/token 等长切，可加 overlap | 基线、无结构文本、递归终止级 | 切断句子/表格/公式；语义边界丢失 |
| 递归分割 | 按分隔符优先级递归：段落 → 行 → 句 → 标点 → 字符 | 通用兜底 | 仍可能切断表格/代码；需要好的分隔符表 |
| 结构感知 | Markdown 标题、HTML DOM、PDF 版面、TOC 树 | 教材/论文/规范/财报 | 依赖解析质量；无结构文本上会过碎 |
| 语义切分 | 相邻句 embedding 相似度断点（如 LlamaIndex `SemanticSplitterNodeParser`，buffer=1，p95） | 无标题长文、主题漂移文本 | 每句一次 embedding；无硬上限；边界随模型版本变化 |
| LLM 辅助 | 命题（Dense X）、LumberChunker、Meta-Chunking、PPL 断点 | 叙事/高价值小语料 | 非确定、贵、边界漂移 |
| 晚切分（late chunking） | 先编码全文，再按 token span 池化 | 长文稠密检索 | 需 token 级输出；对 BGE-M3/Stella 的复现不稳定 |
| 父子/层级 | 子块检索、父块生成；或层级自动合并 | 长章节、手册、需要上下文的问题 | 父子比例/合并阈值难调；两阶段检索可能掉点 |
| Contextual Retrieval | 每块前拼 50–100 token 文档上下文，再入 embedding/BM25 | 指代密集、块不自洽 | LLM 调用成本；上下文幻觉；块自洽时收益小 |
| RAPTOR | 递归聚类 + LLM 摘要树 | 全局总结/主题型问题 | 建树贵、摘要幻觉、难增量 |
| GraphRAG / LazyGraphRAG | 实体图 + 社区摘要 | 多跳/全局关系问题 | 索引 LLM 调用多；简单事实问答不一定优于向量 RAG |

### 2.2 证据表

| 结论 | 证据 | 判断 |
| --- | --- | --- |
| **结构边界最重要** | 2026 placebo-controlled 消融（arXiv:2610.10170）：结构对齐切分比固定窗口高 +0.022/+0.012 cov-nDCG@10；**边界位置的价值是标题路径的 2–4 倍**；LLM chunk context 在 token 预算下不如结构切分 | 主策略：先按作者切的边界切 |
| **标题路径有边际收益** | 同上：真实 heading path 比打乱路径高 +0.010/+0.016；2026 title-chain 研究（arXiv:2608.00824，1600 查询）MRR@5 0.374→0.463 | 值得加，但不能掩盖边界错误 |
| **递归/固定是强基线** | Chroma 2024：recursive 200 token、无 overlap，Recall 88.1%、IoU 6.9；800/400 overlap Recall 85.4%，但 IoU 仅 1.5 | 小块 + 低 overlap 更适合检索；高 overlap 主要伤 IoU |
| **语义切分不默认** | Qu et al. 2025（NAACL Findings）：语义切分只在人工拼接的高主题多样性数据上明显占优；真实文档上常与固定/递归打平 | 可选实验，不做默认 |
| **LLM 切分不默认** | Dense X（EMNLP 2024）：命题 Recall@20 平均 +10.1（无监督 retriever），但需命题化模型/大量 GPU；LumberChunker（EMNLP 2024）+7.37% DCG@20；Meta-Chunking（2024）2Wiki +1.32、耗时 45.8% | 高价值小语料可试点 |
| **Contextual 是厂商自评** | Anthropic 2024：failure@20 5.7%→2.9%（-49%），加 rerank 约 1.9%（-67%）；$1.02/M 文档 token（prompt caching） | 先上零成本标题路径；LLM contextual 按 KB 开关 |
| **父子块证据混合** | LlamaIndex AutoMerging 自测 ≈ baseline（4.27 vs 4.21）；KTH 2025 层级切分多数维度最差；HiChunk 2025 Auto-Merge 在证据密集任务 ER 74.06→81.03；财报 small-to-big 2025 胜率 65% | 做 child 检索 + parent 扩展 + rerank，A/B 决定 |
| **两阶段层级检索可能掉点** | 2026 消融：先路由到 section 再检索 −0.033/−0.015；cross-encoder reranker 能恢复大部分 | 不要先路由；先 child 召回再扩展 |
| **晚切分增益有限** | Jina 2024：BeIR nDCG@10 +1.5–1.9，块越大增益越小；2025 复现报告 BGE-M3/Stella 上不稳定 | 暂缓，尤其不要默认上 BGE-M3 |
| **GraphRAG 不优先** | 数学教材 477 题（2025）：最佳向量 RAG top-10 99.4%，GraphRAG 47K token 反而降低 F1；GraphRAG-Bench 2026 简单事实问答与向量 RAG 持平或更低 | 事实型问答优先向量 RAG；GraphRAG 只做多跳/全局实验 |
| **RAPTOR 成本高** | QuALITY +20% 绝对值；摘要幻觉约 4%；索引贵、难增量 | 暂不做 |

### 2.3 关键结论

- **边界位置 > 标题路径 > LLM 上下文**。先把「在哪切」做对，再考虑增强。
- **结构感知 + 递归尺寸控制**是通用默认；固定窗口只做终止级/基线。
- **语义/LLM 切分不是默认**；它们解决的是「无结构、高价值、可接受不可复现」的窄场景。
- **父子块不是银弹**；简单 parent 扩展 + reranker 比两阶段层级检索更稳。
- **Contextual Retrieval 的数字要打折看**：厂商自评、相对失败率、依赖 prompt caching；先做标题路径，再决定是否付费。

---

## 3. 关键参数

### 3.1 Token / 字符换算（本地实测）

用 `backend/models/BAAI/bge-m3` 的 tokenizer 实测教材样本文本：

| 样本 | 字符数 | token 数 | token/字符 |
| --- | ---: | ---: | ---: |
| 教材正文 | 95 | 66 | 0.695 |
| 标题+编号 | 65 | 45 | 0.692 |
| 混合英文/公式 | 73 | 58 | 0.795 |

结论：

- 约 **0.69–0.80 token/汉字**；不是 1 token/字，也不是 `chars/4`。
- 512 token ≈ **640–740 汉字**（再扣 query，实际约 600–700 汉字）。
- child 300–400 token ≈ **430–570 汉字**。
- 当前 2000 字符 ≈ **1400–1600 token**，超 `bge-reranker-large` 512 上限 2–3 倍。

注意：

- token 比随 tokenizer 版本、文本类型（公式/代码/英文）变化；**必须用实际 tokenizer 标定**。
- 调研笔记里出现过「1.76 token/汉字」的说法，疑似把 `chars/token` 写反；本地实测与之不符，以实测为准。
- Chroma 的「200 规模」二手转述有 token/字符两种说法；数字 88.1/6.9 对得上，定性结论（小块 + 低 overlap 更稳）成立，单位不要照抄。

### 3.2 尺寸与 overlap

| 参数 | 建议 | 说明 |
| --- | --- | --- |
| child 块 | 300–400 token | 给 query 留余量，避免 reranker 截断；BGE-M3 下约 430–570 汉字 |
| parent 块 | 1000–1500 token | 返回给生成模型；约 1400–2100 汉字 |
| overlap | 0–10% 起测 | 检索指标偏好低 overlap；生成连贯性可能偏好高 overlap（CRUD-RAG 2024 中文任务里 overlap 高至 70% 仍有利） |
| min 块 | 100–200 token | 同 heading path 内合并，不跨 section |
| 表格 | 整表 ≤ 1000–1500 token 保留；超长按行组切、重复表头 | 裸表独立成块会掉点；必须带 heading path |
| 代码 | 函数/类为原子块；超长按语句切 | 保留语言围栏；不中间切 |
| 公式 | LaTeX 原子块；补自然语言说明 | 不跨块、不重叠 |
| 图片 | 图标记 + URL 元数据同块；图注用于 embedding | 不把图注和正文拆散 |

### 3.3 中文与任务差异

- CRUD-RAG（TOIS 2024）扫 64–512 token：最佳尺寸与任务相关；overlap 高至 70% 仍有利于连贯性。这说明 **检索指标与生成指标可能给出不同结论**，overlap 要按任务评。
- 中文分句用 `。！？；`，不要只按英文句号；递归分隔符顺序建议：`\n\n` → `\n` → `。！？；` → `，` → 字符。
- 表格/公式/代码在中文教材里占比不低，不能假设「正文就是段落」。

---

## 4. 结构信号与路由

### 4.1 信号优先级

1. **原生 outline**：PDF `PdfReader.outline`（免费，给物理页码，不需要 offset）、DOCX Heading 样式、PPTX 标题占位符、MD/HTML `h1-h6`。
2. **正文标题树**：MinerU `content_list.json` 的 `text_level` + `page_idx`；无 `text_level` 时用编号/字号/加粗聚类。
3. **印刷目录**：正文标题弱时使用；做模糊匹配与页码单调性校验，只作为 `toc_segmentation` 的输入。
4. **LLM 兜底**：以上都不足时抽样判断标题层级；可选、按 hash 缓存、固定模型版本。

工程注意：

- MinerU 的 `text_level` 可能不完整/层级扁平；要按编号、字号、书签重建，并处理跨页表格、重复页眉页脚。
- 印刷目录与正文标题对不上时只记 warning，不阻塞；不要再用「印刷页码 + 固定 offset」。
- 文件 metadata 的路由准确率可能不错，但会「撒谎」；内容信号（每页可提取字符数、图像/文本比、OCR 层、双栏、表格/公式密度）更可靠。Stage 1 先用「后缀分组」把链路跑通，这些页级信号留到 Stage 5 的 PDF parser 再补。

### 4.2 文档画像信号（Stage 5 逐步接入；Stage 1 仅后缀）

建议输出：

```text
source_type / parser_candidates
text_coverage / has_outline / heading_count / max_depth
toc_match_rate / qa_ratio / table_ratio / figure_ratio / code_ratio
language / flags(scanned, encrypted, empty, too_large, unsupported)
reasons（路由依据，写日志/SSE）
```

### 4.3 StrategyRouter

```python
if cfg.strategy != "auto":
    return explicit(cfg.strategy)
if source_type == "pptx":
    return slide
if qa_ratio >= 0.6 and qa_pairs >= 20:
    return qa
if table_ratio >= 0.7 and text_ratio < 0.2:
    return table
if heading_confidence >= 0.65:
    return heading
if toc_match_rate >= 0.6:
    return toc_segmentation
return recursive
```

关键修正：

- **表格/代码首先是块级策略**，在任何策略里都要保护；只有文档主体就是表格/代码时，才升为全文策略。
- `ChunkPlan(strategy, params, reasons, confidence)` 必须落盘/上报；低置信度先 `chunk_preview`，用户可改策略；显式配置永远优先。
- 路由必须可复现：不要用 LLM 做默认路由；确定性阈值 + 日志。

---

## 5. 组装方式

### 5.1 父子块

- child 入 Milvus，parent 入 PG/对象存储；检索命中 child 后按 `parent_chunk_id` 扩展，再 rerank。
- 不要做「先路由到 section 再检索」的两阶段；2026 消融显示会掉点，reranker 能恢复大部分。
- parent-child 不是默认必开：LlamaIndex 自测 ≈ baseline，KTH 2025 层级切分多数维度最差；但 HiChunk/财报 small-to-big 有正收益。用你们自己的 ragas A/B 决定。

### 5.2 上下文头

- 零成本版：`embed_text = " > ".join(heading_path) + "\n" + body`；`text` 存干净正文，展示/生成用干净正文。
- 表格块必须带 heading path；裸表独立成块会掉点（社区实验 nDCG@5 0.227→0.146，带章节标题恢复到 0.292–0.295）。
- LLM contextual（Anthropic 式 50–100 token 上下文）按 KB 开关；按 content hash 缓存；固定模型版本；先测收益再付费。

### 5.3 类型化块与不变量

- `block_type`：`title / paragraph / list / table / image / code / equation / qa`。
- 表格：整表或行组 + 重复表头；表摘要可用于 embedding，原表用于生成。
- 代码：函数/类原子块；语言围栏保留；可加自然语言说明。
- 公式：LaTeX 原子块；不跨块、不重叠。
- 图片：`【图: 简介】` 标记与 URL 元数据必须同块；overlap 区重复资产只归属第一个块。
- QA：一问一答一块；可只 embed 问题，答案随块返回。

### 5.4 确定性与 ID

- 同 IR + 同配置 → 同 chunk 和 ID；排序稳定，不用无序 set。
- `chunk_id` v2：`v2_kb_{kb_key}_doc_{doc_key}_ver_{version_key}_sec_{heading_key}_blk_{type}_{idx:04d}_{content_hash}`（是否含 `ver` 取决于是否保留多版本共存）。
- `stable_key = sha1(kb_id|doc_id|heading_path|block_type|normalized_text)[:16]`，不含 version/config，用于 gold 跨重切对齐。
- `chunk_config_hash` 必须包含：chunker 版本、tokenizer、分隔符、max/min/overlap、parent_child、enrichment 开关、表格/代码策略。
- 语义/LLM 切分若启用，必须固定模型/版本并缓存；否则 ID 不可复现。

---

## 6. 数据模型与版本

### 6.1 四层 + 版本

```text
User
└── KnowledgeBase (kb_id, owner_id, config, collection)
    └── Document (doc_id, source_key, active_version_id)
        └── DocumentVersion (version_id, content_sha256, parser/chunker config snapshot, ir_uri)
            └── Chunk (chunk_id, version_id, parent_chunk_id, heading_path, block_type, ...)
```

规则：

- **document 稳定，version 不可变**；重解析/重切/换配置产新 version。
- `active_version_id` 原子切换；旧 version 软删后 GC。
- 检索默认只查 active version；评测/A-B 可显式指定旧 version。
- chunk ID 是否含 version：若保留多版本共存则含 `ver_{version_key}`；若只保留 active version，可按 version 先删后插。
- `stable_key` 不含 version/config，保证「重切但正文未变」的 gold 可对齐。

### 6.2 Collection

- MVP：一 KB 一 collection（`kb_<sha1(kb_id)[:16]>`），`CollectionResolver` 是唯一知道物理布局的地方。
- 用户/KB 上千后再评估共享 collection + `kb_id` partition key；必须建标量索引；鉴权仍以 PG ACL 为准，metadata filter 不能当唯一鉴权。
- Milvus 默认上限：database 64、collection 65,536（可调）；每个 collection 的索引要 load 到内存，需按活跃度 load/release。
- 旧教材 `tb_<hash>` 与新 `kb_<hash>` 可共存；但既然本次允许破坏性改动，可以一次性迁移，不做兼容层。

### 6.3 幂等矩阵

| content_hash | parse_hash | chunk_config_hash | 动作 |
| --- | --- | --- | --- |
| 相同 | 相同 | 相同 | 跳过 |
| 变化 | — | — | 重解析 + 重切 + 重索引 |
| 相同 | 变化（parser/版本） | 相同 | 重解析；IR 变化则重切 |
| 相同 | 相同 | 变化（策略/参数/enrichment） | 重切 + 重索引，不重解析 |
| 相同 | 相同 | 相同但状态非 indexed | 从失败点重试 |

只有 Indexer `flush` 成功后才写 `indexed`；注册表是事实源。

---

## 7. 框架与产品模式

| 框架/产品 | 关键模式 | 可迁移做法 |
| --- | --- | --- |
| LlamaIndex | `IngestionPipeline` 按序执行 transformations；缓存键 = node + transform；docstore 以 doc_id→hash 判重/upsert；`HierarchicalNodeParser` + `AutoMergingRetriever` | 解析/切分/增强分阶段；缓存按阶段产物；父子节点显式关系 |
| LangChain/LangGraph | Indexing API 用 record manager 做内容哈希；LangGraph checkpointer 做持久执行；interrupt 恢复时节点从头重跑，resume 按调用序号匹配 | 副作用必须幂等；HITL 之前不写库；注册表/产物是事实源 |
| Docling | `DoclingDocument` 层级 + bbox + 阅读序；`HybridChunker` 结构切分 + tokenizer-aware 拆分 + 表头重复 | 结构感知 + token 预算；`contextualize()` 标题路径 |
| Unstructured | `auto/fast/hi_res/ocr_only`；`by_title` 结构切分；元素类型 Title/NarrativeText/Table/FigureCaption | 按文件/页路由解析档位；Title 起新段；Table 独立成块 |
| MinerU | 只做解析；pipeline（CPU/确定性）/vlm（GPU/高精度）；输出 Markdown + JSON（bbox/公式/表格/OCR）；异步 submit→poll | PDF parser adapter；`content_list.json` 作为 IR 来源；200 页/200MB 限制 |
| RAGFlow | Dataset 选解析模板（General/Q&A/Manual/Paper/Book/Laws/Table/Presentation…）；单文档覆盖；自定义流水线版本锁定；父子块；metadata filter | per-KB 默认 + per-document override；配置快照；旧 chunk 不自动重灌 |
| Dify | General / Parent-child / QA；分段模式创建后不可改，分隔符/长度可调 | 策略/模式创建时定；参数调整触发重切并记 config hash |
| FastGPT | KB→Collection→Data；trainingType=chunk/qa；auto/custom；队列 + 阶段状态；导入前预览前 10 块 | 任务状态机；预览后提交 |
| 百炼 | Workspace→KB→Document→Chunk；解析档位；智能切分产出 title/hier_title；metadata_filter；切片/向量/重排配置不可改 | 标题路径进元数据；配置不可变 → 版本快照 |
| LlamaCloud Index V2 | 稳定 `parsed_directory_file_id` + `export_config_id`；`updated_at` 增量；确定性 ID + 按文件 delete-then-insert | 重灌幂等；避免孤儿行 |
| Cohere / Anthropic | embed→rerank→chat+citations；contextual retrieval 在索引侧拼上下文 | 展示用干净原文；上下文只用于索引 |

---

## 8. 推荐架构

```text
prepare
  → 上传目录枚举 + 后缀分组  files_by_type{md/txt/pdf/docx/pptx/html/unknown: [path]}
  → LangGraph 并行 parser    nodes/parsers/{md,txt,pdf,docx,pptx,html,unknown}.py
                            （节点名 = source_type，Send 直接路由；逐文件写 ir.json）
  → ParsedDocument IR       blocks + heading_tree + assets + quality + hints
  → StructureAnalyzer       原生 outline > 正文标题 > 印刷目录 > LLM（可选）
  → StrategyRouter          explicit > 格式特化 > heading > toc > recursive > fixed
  → CompositeChunker        结构边界 → token 递归细分 → 小段合并 → 父子 → 上下文头
  → Enricher                图片简介/表格摘要/代码说明（可选，按 hash 缓存）
  → Indexer                 按 doc_id/version_id 删旧 → 批量 embedding → 写 Milvus/父块存储
  → Registry                content_hash / parse_hash / chunk_config_hash / 状态机
```

核心原则：

- **解析一次，切分多次**：IR 落对象存储/MinIO，state 只放路径/hash；重切不重解析。
- **IR 不进 checkpoint**：大文档 IR 可能几 MB；checkpoint 只放编排状态。
- **Parser/Chunker 节点可插拔**：每个格式一个 LangGraph 节点，节点名 = `source_type`；parser 通过 `DocumentBuilder` 产出 `ParsedDocument`，`finalize` 只汇总状态。不要让 MinerU 成为唯一入口。
- **策略可解释**：`ChunkPlan` 带 `reasons/confidence`；低置信度预览；显式配置优先。
- **确定性优先**：默认不用 LLM 切分；语义/LLM 只做可选实验。

---

## 9. 分期落地

| 阶段 | 交付物 | 退出标准 |
| --- | --- | --- |
| **Stage 1** | `nodes/prepare`（目录枚举 + 后缀分组）、`nodes/parsers/{md,txt}`、`nodes/finalize`、`document.py`（`DocumentBuilder` + `ParsedDocument`）、单元测试 | MD/TXT 可稳定产出 IR；`pytest tests/engine/ingestion` 通过；无外部服务 |
| **Stage 2** | `StructureAnalyzer`、`StrategyRouter`（heading/toc/recursive）、`ChunkPlan` | 固定语料的 profile/route 可复现；低置信度有 reasons |
| **Stage 3** | `CompositeChunker`、tokenizer 标定、chunk ID v2、stable_key | 同 IR + 配置 → 同 chunk/ID；表格/代码/图片不变量通过 |
| **Stage 4** | `Enricher`、`Indexer`、`Registry`、任务状态机、SSE 事件 | MD/TXT 端到端可入库；重灌/删除正确 |
| **Stage 5** | PDF（pypdf 快速路径 + MinerU）、DOCX、PPTX、HTML | 多格式可摄入；扫描版/数字版 PDF 无 offset HITL |
| **Stage 6** | KB/Document/Version、per-KB collection、检索范围、父子回取 | 多文档同 KB 可检索；active version 过滤正确；评测达标 |

Stage 1 只新增内核模块，不动旧链路；等 Stage 4 新链路端到端跑通，再一次性删除旧 `nodes/`、`toc.py`、`cache/toc_cache.py`、`chunk_id.py`。破坏性不等于无序，这样每一步都能测试。

---

## 10. 评测

- 现有 300 题教材 gold 基线：`hyb_50` 的 CP 0.886 / CR 0.909 / FA 0.869 / AR 0.777；深度 rerank 只在 Faithfulness 上显著 +0.020。
- **不要复用旧 gold 评价新切分**：gold 绑定旧 chunk；新路径按文档类型各建 20–50 题（教材/论文/FAQ/合同/PPT/表格）。
- 指标：
  - 检索层：Recall@k、nDCG@10、MRR、token 级 Recall/Precision/IoU。
  - 生成层：ragas Context Precision/Recall + Faithfulness/Answer Relevancy。
  - 系统层：chunk 尺寸分布、摄入耗时、MinerU/LLM 成本、截断率（reranker 512）。
- A/B 矩阵：`fixed` → `recursive` → `heading` → `heading + parent` → `heading + parent + contextual`；配对 bootstrap；按单跳/多跳/表格/公式分层。
- 小样本容易误导：调研里 16 条查询的结论在 40 条时翻转；每类至少几十条。
- 现有 `eval/rag` 是单轮、冻结 prompt，不代表 Agent 端到端行为；读结果保留这个口径。

---

## 11. 暂缓 / 不做

- 语义切分作为默认策略。
- LLM 切分 / Contextual Retrieval 作为默认；只按 KB 开关。
- GraphRAG / RAPTOR 作为默认；先做常规向量 RAG。
- Late chunking 在 BGE-M3 上默认启用；等复现稳定。
- 两阶段层级检索（先路由到 section 再检索）；用 child 检索 + parent 扩展 + rerank。
- 裸表独立成块；表格必须带 heading path。
- 通用路径保留「前 30 页 + 人工 offset」；正文标题树/原生 outline 优先。
- 把 `fixed` 暴露为独立策略；它只做递归终止级/评测基线。

---

## 12. 来源

### 学术/实证

- Chroma 2024, Evaluating Chunking Strategies for Retrieval: https://research.trychroma.com/evaluating-chunking
- Qu et al. 2025, Is Semantic Chunking Worth the Computational Cost?: https://aclanthology.org/2025.findings-naacl.114/
- Does Document Structure Help Dense Retrieval? (2026): https://arxiv.org/abs/2610.10170
- Structure-Aware Semantic Chunking with Title-Chain Prefixes (2026): https://arxiv.org/abs/2608.00824
- Financial Report Chunking for Effective RAG (2024): https://arxiv.org/abs/2402.05131
- Dense X Retrieval (EMNLP 2024): https://aclanthology.org/2024.emnlp-main.845/
- LumberChunker (EMNLP 2024): https://aclanthology.org/2024.findings-emnlp.377/
- Meta-Chunking (2024): https://arxiv.org/abs/2410.12788
- HiChunk (2025): https://arxiv.org/abs/2509.11552
- Late Chunking (2024): https://arxiv.org/abs/2409.04701
- Reconstructing Context (2025, late chunking 复现): https://arxiv.org/abs/2504.19754
- RAPTOR (ICLR 2024): https://arxiv.org/abs/2401.18059
- GraphRAG (2024): https://arxiv.org/abs/2404.16130
- GraphRAG-Bench (2026): https://arxiv.org/abs/2506.05690
- 数学教材 GraphRAG 评测 (2025): https://arxiv.org/abs/2509.16780
- CRUD-RAG (TOIS 2024, 中文): https://arxiv.org/abs/2401.17043
- HOPE (SIGIR 2025): https://arxiv.org/abs/2505.02171
- ColPali (2024): https://arxiv.org/abs/2407.01449

### 框架/产品文档

- LlamaIndex IngestionPipeline: https://developers.llamaindex.ai/python/framework/module_guides/loading/ingestion_pipeline/
- LlamaIndex Node Parsers: https://developers.llamaindex.ai/python/framework/module_guides/loading/node_parsers/modules/
- LlamaIndex AutoMergingRetriever: https://developers.llamaindex.ai/python/framework/integrations/retrievers/auto_merging_retriever/
- LangChain Indexing: https://python.langchain.com/docs/how_to/indexing/
- LangGraph Durable Execution: https://docs.langchain.com/oss/python/langgraph/durable-execution
- LangGraph Interrupts: https://docs.langchain.com/oss/python/langgraph/interrupts
- Docling Document: https://docling-project.github.io/docling/concepts/docling_document/
- Docling Chunking: https://docling-project.github.io/docling/concepts/chunking/
- Unstructured Partitioning: https://docs.unstructured.io/open-source/core-functionality/partitioning
- Unstructured Chunking: https://docs.unstructured.io/open-source/core-functionality/chunking
- MinerU API: https://mineru.net/apiManage/docs
- MinerU 输出格式: https://github.com/opendatalab/MinerU/blob/22f5abb6/docs/zh/reference/output_files.md
- RAGFlow Dataset Configuration: https://ragflow.io/docs/dev/dataset_configuration
- RAGFlow Retrieval Testing: https://ragflow.io/docs/dev/retrieval_testing
- Dify Chunk Settings: https://docs.dify.ai/en/self-host/use-dify/knowledge/create-knowledge/chunking-and-cleaning-text
- Dify Knowledge Pipeline: https://docs.dify.ai/en/self-host/use-dify/knowledge/knowledge-pipeline/create-knowledge-pipeline
- FastGPT Dataset Lifecycle: https://doc.fastgpt.io/en/guide/dataset/lifecycle
- FastGPT Import Data: https://doc.fastgpt.io/en/guide/dataset/import-data
- 阿里百炼 RAG 知识库: https://help.aliyun.com/zh/model-studio/rag-knowledge-base
- LlamaCloud Parse Tiers: https://developers.llamaindex.ai/llamaparse/parse/guides/tiers/
- LlamaCloud Index V2: https://developers.llamaindex.ai/llamaparse/cloud-index-v2/custom_vector_stores/
- Milvus Multi-Tenancy: https://milvus.io/docs/multi_tenancy.md
- Milvus Reranking: https://milvus.io/docs/reranking.md

### 厂商自评（需打折看）

- Anthropic Contextual Retrieval: https://www.anthropic.com/research/contextual-retrieval
- NVIDIA Finding the Best Chunking Strategy: https://developer.nvidia.com/blog/finding-the-best-chunking-strategy-for-accurate-ai-responses/
- Microsoft LazyGraphRAG: https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/

### 社区/工程（小样本，需本地复现）

- BGE-M3 token 实测讨论: https://github.com/volcengine/OpenViking/pull/760
- 表格上下文实验: https://github.com/Arasz/ai-raccoon/blob/main/docs/adr/0082-at-forty-queries-two-table-arms-beat-the-baseline.md
- bge-reranker-large 512 token 讨论: https://huggingface.co/BAAI/bge-reranker-large/discussions/5

---

## 附录 A：本地 BGE-M3 tokenizer 实测

测试环境：`backend/models/BAAI/bge-m3`，`transformers.AutoTokenizer`，`add_special_tokens=False`。

| 样本 | 字符数 | token 数 | token/字符 |
| --- | ---: | ---: | ---: |
| 教材正文（线性表） | 95 | 66 | 0.695 |
| 标题+编号（顺序表） | 65 | 45 | 0.692 |
| 混合英文/公式（时间复杂度） | 73 | 58 | 0.795 |

复测命令（在 `backend/` 下）：

```bash
uv run python -c "
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained('models/BAAI/bge-m3', local_files_only=True)
s = '第 3 章 线性表。线性表是最基本、最常用的一种数据结构。'
ids = t.encode(s, add_special_tokens=False)
print(len(s), len(ids), len(ids)/len(s))
"
```

建议在 Stage 3 用真实语料按文档类型统计 token/字符比，并把 `max_tokens` 改成 tokenizer 预算，不再用字符数。

## 附录 B：证据口径与不确定性

- **厂商自评**：Anthropic 的 35/49/67% 是相对失败率，语料/配置未公开完整复现；NVIDIA、Microsoft 的数字同样。
- **学术评测**：Qu et al.、placebo 消融、GraphRAG-Bench、HiChunk、HOPE 等有实验设置，但语料/任务不同，不能直接外推到中文教材。
- **社区小样本**：表格上下文实验、BGE-M3 token 讨论等样本小；只当方向信号，必须本地复现。
- **Chroma 单位**：原文按 token 计，二手转述有按字符计的版本；结论（小块 + 低 overlap 更稳）定性成立，具体数字不要跨 tokenizer 套用。
- **token 比**：随 tokenizer/文本类型变化；本附录的 0.69–0.80 是本地 BGE-M3 + 教材样本的实测值，不是通用常数。
- **2026 年预印本**：arXiv:2610.10170、2608.00824 等较新，引用前确认版本/同行评审状态。
