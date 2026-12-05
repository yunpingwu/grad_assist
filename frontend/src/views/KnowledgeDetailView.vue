<script setup lang="ts">
/**
 * 知识库详情：资料列表与摄入任务。
 * - 资料来自 knowledge.documents，展示已成功入库的文件名与分块数
 * - 上传后轮询任务状态；终态刷新 KB 计数与资料列表
 */
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useDialog, useMessage } from 'naive-ui'
import {
  cancelIngestionTask,
  clearKnowledgeBaseContent,
  getIngestionTask,
  listIngestionTasks,
  listKnowledgeDocuments,
  retryIngestionTask,
  uploadKnowledgeDocuments,
} from '../api/knowledge'
import type {
  IngestionStage,
  IngestionTaskInfo,
  IngestionTaskStatus,
  KnowledgeDocumentInfo,
} from '../api/types'
import { useKnowledgeStore } from '../stores/knowledge'
import { kbIconColor } from '../utils/colors'

const FILE_ACCEPT = '.md,.markdown,.txt,.text,.pdf,.docx,.pptx,.html,.htm'
const STAGE_LABELS: Record<IngestionStage, string> = {
  queued: '排队中',
  parsing: '解析中',
  chunking: '切分中',
  enriching: '校验/增强中',
  indexing: '索引中',
  finished: '已完成',
}
const STATUS_LABELS: Record<IngestionTaskStatus, string> = {
  queued: '排队中',
  running: '进行中',
  succeeded: '已完成',
  partial: '部分成功',
  failed: '失败',
  cancelled: '已取消',
}
const STAGE_PROGRESS: Record<IngestionStage, number> = {
  queued: 5,
  parsing: 20,
  chunking: 45,
  enriching: 65,
  indexing: 85,
  finished: 100,
}

const route = useRoute()
const router = useRouter()
const knowledge = useKnowledgeStore()
const dialog = useDialog()
const message = useMessage()

const kbId = computed(() => (Array.isArray(route.params.id) ? route.params.id[0] : route.params.id) || '')
const kb = computed(() => knowledge.byId(kbId.value))

const fileInput = ref<HTMLInputElement | null>(null)
const task = ref<IngestionTaskInfo | null>(null)
const documents = ref<KnowledgeDocumentInfo[]>([])
const documentsLoading = ref(false)
const uploadError = ref('')
const uploading = ref(false)
let pollTimer: number | undefined

const taskActive = computed(
  () => task.value?.status === 'queued' || task.value?.status === 'running',
)
const canRetry = computed(
  () =>
    task.value?.status === 'failed' ||
    task.value?.status === 'partial' ||
    task.value?.status === 'cancelled',
)
const statusLabel = computed(() =>
  task.value ? (STATUS_LABELS[task.value.status] ?? task.value.status) : '',
)
const stageLabel = computed(() =>
  task.value ? (STAGE_LABELS[task.value.stage] ?? task.value.stage) : '',
)
const progressPercent = computed(() =>
  task.value ? (STAGE_PROGRESS[task.value.stage] ?? 5) : 0,
)

function isTerminal(status: IngestionTaskStatus): boolean {
  return status === 'succeeded' || status === 'partial' || status === 'failed' || status === 'cancelled'
}

function stopPolling(): void {
  if (pollTimer !== undefined) {
    window.clearTimeout(pollTimer)
    pollTimer = undefined
  }
}

function startPolling(): void {
  stopPolling()
  const current = task.value
  if (!current || isTerminal(current.status)) return
  const taskId = current.task_id
  const currentKb = kbId.value

  async function tick(): Promise<void> {
    try {
      const next = await getIngestionTask(currentKb, taskId)
      if (kbId.value !== currentKb) return
      task.value = next
      if (isTerminal(next.status)) {
        await Promise.all([
          knowledge.refresh().catch(() => undefined),
          loadDocuments(currentKb),
        ])
        return
      }
    } catch (err) {
      uploadError.value = (err as Error).message
      return
    }
    pollTimer = window.setTimeout(() => void tick(), 1000)
  }

  pollTimer = window.setTimeout(() => void tick(), 1000)
}

async function loadDocuments(id: string): Promise<void> {
  if (!id) return
  documentsLoading.value = true
  try {
    const items = await listKnowledgeDocuments(id)
    if (kbId.value === id) documents.value = items
  } catch (err) {
    if (kbId.value === id) uploadError.value = (err as Error).message
  } finally {
    if (kbId.value === id) documentsLoading.value = false
  }
}

async function loadLatestTask(id: string): Promise<void> {
  stopPolling()
  uploadError.value = ''
  try {
    const [latest] = await listIngestionTasks(id, 1)
    if (kbId.value !== id) return
    task.value = latest ?? null
    if (latest && !isTerminal(latest.status)) startPolling()
  } catch {
    // 任务列表失败不阻塞详情；上传时会重新显示错误
  }
}

function openFilePicker(): void {
  if (uploading.value || taskActive.value) return
  fileInput.value?.click()
}

async function handleFiles(event: Event): Promise<void> {
  const input = event.target as HTMLInputElement
  const files = Array.from(input.files ?? [])
  input.value = ''
  if (!files.length) return
  uploadError.value = ''
  uploading.value = true
  try {
    task.value = await uploadKnowledgeDocuments(kbId.value, files)
    startPolling()
  } catch (err) {
    uploadError.value = (err as Error).message
  } finally {
    uploading.value = false
  }
}

async function cancelTask(): Promise<void> {
  const current = task.value
  if (!current) return
  try {
    task.value = await cancelIngestionTask(kbId.value, current.task_id)
    stopPolling()
    await knowledge.refresh().catch(() => undefined)
    message.success('任务已取消')
  } catch (err) {
    uploadError.value = (err as Error).message
  }
}

async function retryTask(): Promise<void> {
  const current = task.value
  if (!current) return
  try {
    uploadError.value = ''
    task.value = await retryIngestionTask(kbId.value, current.task_id)
    startPolling()
    message.success('任务已重新排队')
  } catch (err) {
    uploadError.value = (err as Error).message
  }
}

watch(
  () => kb.value?.id,
  (id) => {
    if (!id) return
    documents.value = []
    void loadLatestTask(id)
    void loadDocuments(id)
  },
  { immediate: true },
)

onMounted(async () => {
  if (!knowledge.bases.length) {
    await knowledge.refresh().catch(() => undefined)
  }
})

onBeforeUnmount(stopPolling)

function initialOf(name: string): string {
  return name.trim().slice(0, 1).toUpperCase() || 'K'
}

function fmtTime(iso: string): string {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return ''
  return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`
}

function clearKb(): void {
  const current = kb.value
  if (!current) return
  dialog.warning({
    title: '清空知识库内容',
    content: `确定清空「${current.name}」里的全部资料吗？文档、向量和上传文件都会被删除，此操作不可恢复。`,
    positiveText: '清空',
    negativeText: '取消',
    onPositiveClick: async () => {
      try {
        await clearKnowledgeBaseContent(current.id)
        stopPolling()
        task.value = null
        documents.value = []
        await knowledge.refresh()
        message.success('知识库内容已清空')
      } catch (err) {
        message.error((err as Error).message)
      }
    },
  })
}

function removeKb(): void {
  const current = kb.value
  if (!current) return
  dialog.warning({
    title: '删除知识库',
    content: `确定删除「${current.name}」吗？此操作不可恢复。`,
    positiveText: '删除',
    negativeText: '取消',
    onPositiveClick: async () => {
      try {
        await knowledge.remove(current.id)
        message.success('知识库已删除')
        void router.replace({ name: 'knowledge' })
      } catch (err) {
        message.error((err as Error).message)
      }
    },
  })
}
</script>

<template>
  <main class="detail-page">
    <button class="back-link" type="button" @click="router.push({ name: 'knowledge' })">
      <span aria-hidden="true">←</span>
      知识库
    </button>

    <section v-if="!kb" class="not-found">
      <h1>知识库不存在</h1>
      <p>它可能已被删除，或链接有误。</p>
      <button class="primary-btn" type="button" @click="router.push({ name: 'knowledge' })">返回知识库</button>
    </section>

    <template v-else>
      <header class="kb-head">
        <div class="kb-title-row">
          <span class="kb-icon" :style="{ background: kbIconColor(kb.id) }">{{ initialOf(kb.name) }}</span>
          <div class="kb-title-copy">
            <div class="title-line">
              <h1>{{ kb.name }}</h1>
              <span class="kb-type">知识库</span>
            </div>
            <p class="kb-desc">{{ kb.description || '还没有描述。' }}</p>
          </div>
        </div>
        <div class="kb-actions">
          <button
            class="ghost-btn"
            type="button"
            @click="router.push({ name: 'chat', query: { kb: kb.id, new: String(Date.now()) } })"
          >
            用它对话
          </button>
          <button
            class="primary-btn"
            type="button"
            :disabled="uploading || taskActive"
            @click="openFilePicker"
          >
            <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
              <path d="M12 5v14M5 12h14" />
            </svg>
            {{ uploading ? '上传中…' : '添加资料' }}
          </button>
          <button
            v-if="kb.documentCount > 0 && !taskActive"
            class="ghost-btn danger"
            type="button"
            @click="clearKb"
          >
            清空内容
          </button>
          <button
            class="ghost-btn danger"
            type="button"
            @click="removeKb"
          >
            删除
          </button>
        </div>
      </header>

      <section class="metrics" aria-label="知识库统计">
        <div class="metric">
          <span>文档</span>
          <strong>{{ kb.documentCount }}</strong>
        </div>
        <div class="metric">
          <span>状态</span>
          <strong>{{ kb.status === 'active' ? '正常' : kb.status }}</strong>
        </div>
        <div class="metric">
          <span>创建时间</span>
          <strong class="metric-date">{{ fmtTime(kb.createdAt) }}</strong>
        </div>
      </section>

      <div class="detail-grid">
        <!-- 资料列表 + 上传/任务进度 -->
        <section class="panel document-panel">
          <header class="panel-head">
            <div>
              <h2>资料</h2>
              <p>{{ documents.length ? '已入库文档' : '添加后会显示文件名与分块数' }}</p>
            </div>
            <span v-if="documents.length" class="panel-count">{{ documents.length }}</span>
            <input
              ref="fileInput"
              class="hidden-file"
              type="file"
              multiple
              :accept="FILE_ACCEPT"
              @change="handleFiles"
            />
          </header>

          <p v-if="uploadError" class="notice">{{ uploadError }}</p>

          <div v-if="task" class="task-card">
            <div class="task-head">
              <span class="task-status" :class="task.status">{{ statusLabel }}</span>
              <span class="task-stage">{{ stageLabel }}</span>
            </div>
            <div class="task-progress">
              <span :style="{ width: `${progressPercent}%` }" />
            </div>
            <p class="task-meta">
              {{ task.success_count }}/{{ task.file_count }} 份成功
              <template v-if="task.failed_count"> · {{ task.failed_count }} 份失败</template>
            </p>
            <p v-if="task.error" class="task-error">{{ task.error }}</p>
            <div v-if="taskActive || canRetry" class="task-actions">
              <button v-if="taskActive" class="ghost-btn small" type="button" @click="cancelTask">
                取消任务
              </button>
              <button v-if="canRetry" class="ghost-btn small" type="button" @click="retryTask">
                重试
              </button>
            </div>
          </div>

          <div v-if="documentsLoading" class="documents-loading">正在加载资料…</div>

          <ul v-else-if="documents.length" class="document-list">
            <li v-for="document in documents" :key="document.doc_id" class="document-row">
              <span class="document-icon" aria-hidden="true">
                <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.6">
                  <path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z" />
                  <path d="M14 3v6h6" />
                </svg>
              </span>
              <div class="document-main">
                <span class="document-name" :title="document.filename">{{ document.filename }}</span>
                <span class="document-meta">
                  {{ document.chunk_count }} 个分块 · {{ fmtTime(document.updated_at) }}
                </span>
              </div>
            </li>
          </ul>

          <div v-else class="empty-documents">
            <div class="empty-visual" aria-hidden="true">
              <svg viewBox="0 0 24 24" width="30" height="30" fill="none" stroke="currentColor" stroke-width="1.5">
                <path d="M12 16V4M7 9l5-5 5 5" />
                <path d="M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4" />
              </svg>
            </div>
            <h3>{{ kb.documentCount ? `已入库 ${kb.documentCount} 份文档` : '还没有资料' }}</h3>
            <p v-if="kb.documentCount">文档明细正在同步，稍后刷新页面再看。</p>
            <p v-else>支持 Markdown / TXT / PDF / DOCX / PPTX / HTML。上传后会经历解析、切分与向量索引。</p>
          </div>
        </section>
      </div>
    </template>
  </main>
</template>

<style scoped>
.detail-page {
  flex: 1;
  width: min(1180px, 100%);
  margin: 0 auto;
  padding: 30px clamp(24px, 4vw, 56px) 72px;
  animation: page-in 0.4s var(--ease-out) both;
}

.back-link {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  margin-bottom: 22px;
  padding: 0;
  border: none;
  background: none;
  color: var(--ink-3);
  font-size: 13.5px;
}

.back-link:hover {
  color: var(--ink);
}

.kb-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 24px;
}

.kb-title-row {
  display: flex;
  align-items: flex-start;
  gap: 15px;
  min-width: 0;
}

.kb-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 52px;
  height: 52px;
  flex: 0 0 52px;
  border-radius: 14px;
  color: #fff;
  font-size: 24px;
  font-weight: 700;
  box-shadow: inset 0 -10px 20px rgba(0, 0, 0, 0.14);
}

.kb-title-copy {
  min-width: 0;
}

.title-line {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.title-line h1 {
  font-family: var(--font-display);
  font-size: clamp(1.75rem, 3.6vw, 2.3rem);
  line-height: 1.25;
  letter-spacing: -0.03em;
  overflow-wrap: anywhere;
}

.kb-type {
  padding: 3px 8px;
  border-radius: 999px;
  font-size: 12px;
}


.kb-desc {
  margin-top: 8px;
  max-width: 58ch;
  color: var(--ink-2);
  font-size: 14px;
  line-height: 1.7;
}

.kb-actions {
  display: flex;
  align-items: center;
  gap: 9px;
  flex-shrink: 0;
}

.primary-btn,
.ghost-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  height: 38px;
  padding: 0 15px;
  border-radius: 9px;
  font-size: 14px;
  font-weight: 600;
  transition: background 0.2s var(--ease-out), border-color 0.2s var(--ease-out), opacity 0.2s var(--ease-out);
}

.primary-btn {
  border: 1px solid var(--accent);
  background: var(--accent);
  color: #fff;
}

.primary-btn:hover:not(:disabled) {
  background: var(--accent-deep);
  border-color: var(--accent-deep);
}

.primary-btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.ghost-btn {
  border: 1px solid var(--line);
  background: var(--surface);
  color: var(--ink-2);
}

.ghost-btn:hover:not(:disabled) {
  border-color: var(--ink-3);
  color: var(--ink);
}

.ghost-btn:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}

.ghost-btn.danger:hover:not(:disabled) {
  border-color: var(--bad);
  color: var(--bad);
}

.ghost-btn.small {
  height: 31px;
  padding: 0 11px;
  font-size: 12.5px;
}

.metrics {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  margin: 28px 0 24px;
  border: 1px solid var(--line);
  border-radius: 12px;
  background: var(--surface);
  overflow: hidden;
}

.metric {
  padding: 14px 18px;
  border-right: 1px solid var(--line);
}

.metric:last-child {
  border-right: none;
}

.metric span {
  display: block;
  margin-bottom: 4px;
  color: var(--ink-3);
  font-size: 12.5px;
}

.metric strong {
  font-family: var(--font-display);
  font-size: 20px;
  letter-spacing: -0.02em;
}

.metric-date {
  font-size: 14px !important;
  font-weight: 600;
}

.detail-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 18px;
  align-items: start;
}

.panel {
  border: 1px solid var(--line);
  border-radius: 12px;
  background: var(--surface);
  overflow: hidden;
}

.panel-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  padding: 17px 18px 14px;
  border-bottom: 1px solid var(--line);
}

.panel-head h2 {
  font-size: 14px;
  font-weight: 700;
}

.panel-head p {
  margin-top: 3px;
  color: var(--ink-3);
  font-size: 12px;
}

.panel-count {
  font-family: var(--font-mono);
  color: var(--ink-3);
  font-size: 12px;
}

.documents-loading {
  padding: 30px 18px;
  color: var(--ink-3);
  font-size: 13px;
  text-align: center;
}

.document-list {
  list-style: none;
}

.document-row {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 14px 18px;
  border-bottom: 1px solid var(--line);
}

.document-row:last-child {
  border-bottom: none;
}

.document-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 34px;
  height: 34px;
  flex: 0 0 34px;
  border-radius: 9px;
  background: var(--paper);
  color: var(--ink-3);
}

.document-main {
  display: flex;
  min-width: 0;
  flex-direction: column;
  gap: 4px;
}

.document-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--ink);
  font-size: 14px;
  font-weight: 600;
}

.document-meta {
  color: var(--ink-3);
  font-size: 12px;
}

.hidden-file {
  display: none;
}

.notice {
  margin: 10px;
  padding: 10px 14px;
  border: 1px solid #f0d7ad;
  border-radius: 9px;
  background: #fffaf0;
  color: #8a5b13;
  font-size: 13px;
}

.task-card {
  margin: 12px;
  padding: 14px;
  border: 1px solid var(--line);
  border-radius: 10px;
  background: var(--surface);
}

.task-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}

.task-status {
  padding: 3px 8px;
  border-radius: 999px;
  background: var(--accent-soft);
  color: var(--accent);
  font-size: 11.5px;
  font-weight: 600;
}

.task-status.succeeded {
  background: var(--ok-soft);
  color: var(--ok);
}

.task-status.partial {
  background: rgba(138, 91, 19, 0.12);
  color: #8a5b13;
}

.task-status.failed,
.task-status.cancelled {
  background: rgba(180, 35, 24, 0.1);
  color: #b42318;
}

.task-stage {
  color: var(--ink-3);
  font-size: 12px;
}

.task-progress {
  height: 6px;
  margin: 11px 0 9px;
  border-radius: 999px;
  background: var(--line);
  overflow: hidden;
}

.task-progress span {
  display: block;
  height: 100%;
  border-radius: inherit;
  background: var(--accent);
  transition: width 0.3s var(--ease-out);
}

.task-meta {
  color: var(--ink-2);
  font-size: 13px;
}

.task-error {
  max-height: 120px;
  margin-top: 8px;
  overflow-y: auto;
  color: #b42318;
  font-size: 12px;
  line-height: 1.6;
  white-space: pre-wrap;
}

.task-actions {
  display: flex;
  gap: 8px;
  margin-top: 10px;
}

.empty-documents {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  min-height: 360px;
  padding: 36px 20px;
  text-align: center;
}

.empty-visual {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 62px;
  height: 62px;
  border-radius: 16px;
  background: var(--paper);
  color: var(--ink-3);
}

.empty-documents h3 {
  margin-top: 16px;
  font-size: 16px;
}

.empty-documents p {
  margin: 8px auto 18px;
  max-width: 46ch;
  color: var(--ink-2);
  font-size: 13.5px;
  line-height: 1.75;
}

.not-found {
  padding: 90px 20px;
  text-align: center;
}

.not-found h1 {
  font-size: 23px;
}

.not-found p {
  margin: 8px 0 20px;
  color: var(--ink-2);
  font-size: 14px;
}

@keyframes page-in {
  from {
    opacity: 0;
    transform: translateY(8px);
  }
  to {
    opacity: 1;
    transform: none;
  }
}

@media (max-width: 900px) {
  .kb-head {
    flex-direction: column;
  }

  .detail-grid {
    grid-template-columns: 1fr;
  }

  .metrics {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }

  .metric:nth-child(2) {
    border-right: none;
  }

  .metric:nth-child(-n + 2) {
    border-bottom: 1px solid var(--line);
  }
}

@media (max-width: 560px) {
  .detail-page {
    padding: 24px 18px 56px;
  }

  .kb-actions {
    width: 100%;
  }

  .kb-actions .primary-btn {
    flex: 1;
  }
}
</style>
