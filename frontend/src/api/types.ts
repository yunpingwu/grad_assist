/* ============================================================
   后端接口类型定义：只保留当前在用的响应结构
   ============================================================ */

/** GET /knowledge-bases 知识库条目（PG knowledge.knowledge_bases） */
export interface KnowledgeBaseInfo {
  id: string
  name: string
  description: string
  status: string
  document_count: number
  created_at: string
  updated_at: string
}

/** GET /knowledge-bases 分页响应；total 是 KB 数，total_documents 是全量文档合计 */
export interface KnowledgeBasePage {
  items: KnowledgeBaseInfo[]
  total: number
  page: number
  page_size: number
  total_documents: number
}

/** GET /knowledge-bases/{id}/documents 已入库文档 */
export interface KnowledgeDocumentInfo {
  doc_id: string
  filename: string
  chunk_count: number
  created_at: string
  updated_at: string
}

/** GET /knowledge-bases/{id}/documents 分页响应；total 用于分页器，默认每页 10 条 */
export interface KnowledgeDocumentPage {
  items: KnowledgeDocumentInfo[]
  total: number
  page: number
  page_size: number
}

/** 摄入任务状态：queued → running → succeeded/partial/failed/cancelled */
export type IngestionTaskStatus =
  | 'queued'
  | 'running'
  | 'succeeded'
  | 'partial'
  | 'failed'
  | 'cancelled'

/** 摄入阶段：前端用于显示解析/切分/增强/索引进度 */
export type IngestionStage =
  | 'queued'
  | 'parsing'
  | 'chunking'
  | 'enriching'
  | 'indexing'
  | 'finished'

/** POST /knowledge-bases/{id}/documents 与任务查询响应 */
export interface IngestionTaskInfo {
  task_id: string
  kb_id: string
  status: IngestionTaskStatus
  stage: IngestionStage
  file_count: number
  success_count: number
  failed_count: number
  error: string | null
  created_at: string
  updated_at: string
  finished_at: string | null
}

/** 处理过程时间线里的一步：思考（thought）或工具结果（tool），按到达顺序穿插 */
export type StepItem =
  | { type: 'thought'; content: string }
  | { type: 'tool'; name: string; content?: string }

/** GET /assistant/sessions 会话摘要 */
export interface SessionInfo {
  session_id: string
  /** 首条用户提问（侧栏标题）；截断由后端完成 */
  title: string
  updated_at: string
  message_count: number
  /** 最新用户问题原文；截断等展示整形由前端负责 */
  last_question: string
  /** 会话锁定的单库；null 表示简单对话 */
  kb_id: string | null
  kb_name: string | null
}

/** GET /assistant/history 会话消息与知识库范围 */
export interface HistoryResponse {
  messages: HistoryMessage[]
  kb_id: string | null
  kb_name: string | null
}

/** GET /assistant/history 消息条目 */
export interface HistoryMessage {
  role: 'user' | 'assistant'
  content: string
  /** 思考 + 检索工具结果按真实顺序穿插的时间线（历史回显折叠展示） */
  steps?: StepItem[]
}

/** 对话模型配置（用户本地偏好）：切换/新增模型用，随 /assistant/chat 请求传给后端 */
export interface ModelConfig {
  /** 本地唯一 id（uuid） */
  id: string
  /** 展示名（用户起名，如「DeepSeek 主力」） */
  label: string
  /** 模型名（OpenAI 兼容，如 deepseek-v4-flash） */
  model: string
  /** OpenAI 兼容地址 */
  base_url: string
  /** 密钥 */
  api_key: string
}
