<script setup lang="ts">
/**
 * 知识库详情：资料列表与摄入任务。
 * - 添加资料进入独立任务页（不遮罩背景）：多选/拖入文件先入队，可逐个删除，
 *   点「开始任务」才真正上传；任务状态栏放在任务页内，关闭任务页不影响后台轮询
 * - 资料列表只保留名称、分块数、创建时间三列，按后端分页（每页 10 条）
 * - 任务完成/失败后刷新资料列表；成功时回到第一页看新入库文档
 */
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useDialog, useMessage } from 'naive-ui'
import {
  cancelIngestionTask,
  clearKnowledgeBaseContent,
  deleteKnowledgeDocument,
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
const ACCEPTED_EXTENSIONS = new Set(FILE_ACCEPT.split(','))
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
const docPage = ref(1)
const docPageSize = 10
const docTotal = ref(0)
/** 「添加资料」任务页：先堆积文件，点「开始任务」才真正创建一个摄入任务 */
const uploadTaskOpen = ref(false)
const uploadQueue = ref<File[]>([])
const startingTask = ref(false)
const queueError = ref('')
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
const statusClass = computed(() => task.value?.status ?? 'idle')
const statusMeta = computed(() => {
  const current = task.value
  if (!current) return '暂无进行中的任务'
  const failed = current.failed_count ? ` · ${current.failed_count} 份失败` : ''
  return `${current.success_count}/${current.file_count} 份成功${failed}`
})
const totalQueueSize = computed(() => uploadQueue.value.reduce((sum, file) => sum + file.size, 0))
const docPageCount = computed(() => Math.max(1, Math.ceil(docTotal.value / docPageSize)))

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
        // 新入库文档按更新时间倒序落在第一页；失败/取消则留在当前页
        if (next.status === 'succeeded' || next.status === 'partial') {
          docPage.value = 1
        }
        await Promise.all([
          knowledge.refresh().catch(() => undefined),
          loadDocuments(currentKb, docPage.value),
        ])
        return
      }
    } catch (err) {
      message.error((err as Error).message)
      return
    }
    pollTimer = window.setTimeout(() => void tick(), 1000)
  }

  pollTimer = window.setTimeout(() => void tick(), 1000)
}

async function loadDocuments(id: string, page: number = docPage.value): Promise<void> {
  if (!id) return
  documentsLoading.value = true
  try {
    const result = await listKnowledgeDocuments(id, page, docPageSize)
    if (kbId.value !== id) return
    documents.value = result.items
    docTotal.value = result.total
    // 后端会把越界页码夹回最后一页，以后端返回的 page 为准
    docPage.value = result.page
  } catch (err) {
    if (kbId.value === id) message.error((err as Error).message)
  } finally {
    if (kbId.value === id) documentsLoading.value = false
  }
}

function changeDocPage(page: number): void {
  if (page === docPage.value) return
  void loadDocuments(kbId.value, page)
}

async function loadLatestTask(id: string): Promise<void> {
  stopPolling()
  try {
    const [latest] = await listIngestionTasks(id, 1)
    if (kbId.value !== id) return
    task.value = latest ?? null
    if (latest && !isTerminal(latest.status)) startPolling()
  } catch {
    // 任务列表失败不阻塞详情；上传时会重新显示错误
  }
}

function back(): void {
  if (uploadTaskOpen.value) {
    closeUploadTask()
    return
  }
  void router.push({ name: 'knowledge' })
}

function openUploadTask(): void {
  // 任务进行中也允许打开：任务页里显示状态栏，关闭后仍可从「任务进行中」按钮回来
  if (startingTask.value) return
  uploadQueue.value = []
  queueError.value = ''
  uploadTaskOpen.value = true
}

function closeUploadTask(): void {
  if (startingTask.value) return
  uploadTaskOpen.value = false
  uploadQueue.value = []
  queueError.value = ''
}

function openFilePicker(): void {
  if (startingTask.value) return
  fileInput.value?.click()
}

function queueKey(file: File): string {
  return `${file.name}|${file.size}|${file.lastModified}`
}

function formatSize(n: number): string {
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`
  return `${(n / 1024 / 1024).toFixed(1)} MB`
}

function addFiles(files: File[]): void {
  if (!files.length) return
  const unsupported = files.filter((file) => {
    const index = file.name.lastIndexOf('.')
    const ext = index >= 0 ? file.name.slice(index).toLowerCase() : ''
    return !ACCEPTED_EXTENSIONS.has(ext)
  })
  const accepted = files.filter((file) => !unsupported.includes(file))
  const existing = new Set(uploadQueue.value.map(queueKey))
  const fresh = accepted.filter((file) => !existing.has(queueKey(file)))
  uploadQueue.value = [...uploadQueue.value, ...fresh]
  queueError.value = unsupported.length
    ? `已跳过不支持的文件：${unsupported.map((file) => file.name).join('、')}`
    : ''
}

function handleFiles(event: Event): void {
  const input = event.target as HTMLInputElement
  addFiles(Array.from(input.files ?? []))
  input.value = ''
}

function handleDrop(event: DragEvent): void {
  event.preventDefault()
  addFiles(Array.from(event.dataTransfer?.files ?? []))
}

function removeQueued(index: number): void {
  uploadQueue.value = uploadQueue.value.filter((_, i) => i !== index)
}

async function startUploadTask(): Promise<void> {
  if (!uploadQueue.value.length || startingTask.value || taskActive.value) return
  startingTask.value = true
  queueError.value = ''
  try {
    task.value = await uploadKnowledgeDocuments(kbId.value, uploadQueue.value.slice())
    // 任务页保持打开：状态栏就地显示进度，完成后再露出添加区
    uploadQueue.value = []
    startPolling()
    message.success('任务已开始')
  } catch (err) {
    queueError.value = (err as Error).message
  } finally {
    startingTask.value = false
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
    message.error((err as Error).message)
  }
}

async function retryTask(): Promise<void> {
  const current = task.value
  if (!current) return
  try {
    task.value = await retryIngestionTask(kbId.value, current.task_id)
    startPolling()
    message.success('任务已重新排队')
  } catch (err) {
    message.error((err as Error).message)
  }
}

watch(
  () => kb.value?.id,
  (id) => {
    if (!id) return
    documents.value = []
    docTotal.value = 0
    docPage.value = 1
    uploadTaskOpen.value = false
    uploadQueue.value = []
    queueError.value = ''
    void loadLatestTask(id)
    void loadDocuments(id, 1)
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
  const pad = (n: number): string => String(n).padStart(2, '0')
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`
}

function removeDocument(document: KnowledgeDocumentInfo): void {
  if (taskActive.value) {
    message.warning('摄入任务进行中，完成后再删除资料')
    return
  }
  dialog.warning({
    title: '删除资料',
    content: `确定从知识库删除「${document.filename}」吗？该资料的全部分块、图片和表格会一并删除，此操作不可恢复。`,
    positiveText: '删除',
    negativeText: '取消',
    onPositiveClick: async () => {
      try {
        await deleteKnowledgeDocument(kbId.value, document.doc_id)
        message.success('资料已删除')
        // 删掉最后一页最后一条时后端会把页码夹回上一页，以响应中的 page 为准
        await Promise.all([
          loadDocuments(kbId.value, docPage.value),
          knowledge.refresh().catch(() => undefined),
        ])
      } catch (err) {
        message.error((err as Error).message)
      }
    },
  })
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
        docTotal.value = 0
        docPage.value = 1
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
    <button class="back-link" type="button" @click="back">
      <span aria-hidden="true">←</span>
      {{ uploadTaskOpen ? '返回知识库详情' : '知识库' }}
    </button>

    <section v-if="!kb" class="not-found">
      <h1>知识库不存在</h1>
      <p>它可能已被删除，或链接有误。</p>
      <button class="primary-btn" type="button" @click="router.push({ name: 'knowledge' })">返回知识库</button>
    </section>

    <section v-else-if="uploadTaskOpen" class="task-page" aria-label="添加资料任务">
      <header class="task-page-head">
        <div>
          <span class="task-kicker">{{ kb.name }}</span>
          <h2>添加资料</h2>
          <p>选择多个文件加入列表，确认后统一创建摄入任务。</p>
        </div>
        <button
          class="task-page-close"
          type="button"
          aria-label="关闭"
          :disabled="startingTask"
          @click="closeUploadTask"
        >
          ✕
        </button>
      </header>

      <section class="status-bar" :class="statusClass" aria-live="polite">
        <span class="status-dot" aria-hidden="true" />
        <div class="status-copy">
          <div class="status-line">
            <strong class="status-title">{{ task ? statusLabel : '就绪' }}</strong>
            <span v-if="task" class="status-stage">{{ stageLabel }}</span>
            <span class="status-meta">{{ statusMeta }}</span>
          </div>
          <p v-if="task?.error" class="status-error">{{ task.error }}</p>
        </div>
        <div v-if="task" class="status-progress" aria-hidden="true">
          <span :style="{ width: `${progressPercent}%` }" />
        </div>
        <div class="status-actions">
          <button v-if="taskActive" class="ghost-btn small" type="button" @click="cancelTask">
            取消任务
          </button>
          <button v-if="canRetry" class="ghost-btn small" type="button" @click="retryTask">
            重试
          </button>
        </div>
      </section>

      <input
        ref="fileInput"
        class="hidden-file"
        type="file"
        multiple
        :accept="FILE_ACCEPT"
        @change="handleFiles"
      />

      <template v-if="!taskActive">
        <button
          class="task-drop"
          type="button"
          @click="openFilePicker"
          @dragover.prevent
          @drop.prevent="handleDrop"
        >
          <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
            <path d="M12 16V4M7 9l5-5 5 5" />
            <path d="M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4" />
          </svg>
          <strong>点击选择或拖入文件</strong>
          <span>支持 Markdown / TXT / PDF / DOCX / PPTX / HTML，可多选</span>
        </button>

        <ul v-if="uploadQueue.length" class="queue-list">
          <li v-for="(file, index) in uploadQueue" :key="queueKey(file)" class="queue-row">
            <span class="queue-name" :title="file.name">{{ file.name }}</span>
            <span class="queue-size">{{ formatSize(file.size) }}</span>
            <button
              class="queue-del"
              type="button"
              title="移除"
              aria-label="移除"
              :disabled="startingTask"
              @click="removeQueued(index)"
            >
              ✕
            </button>
          </li>
        </ul>
        <p v-else class="queue-empty">还没有选择文件。</p>

        <p v-if="queueError" class="queue-error">{{ queueError }}</p>

        <footer class="task-page-foot">
          <span class="queue-summary">{{ uploadQueue.length }} 个文件 · {{ formatSize(totalQueueSize) }}</span>
          <button
            class="primary-btn"
            type="button"
            :disabled="!uploadQueue.length || startingTask"
            @click="startUploadTask"
          >
            {{ startingTask ? '创建中…' : '开始任务' }}
          </button>
        </footer>
      </template>

      <div v-else class="task-running">
        <span class="task-running-dot" aria-hidden="true" />
        <p>任务进行中，完成后可继续添加资料；关闭本页不影响后台处理。</p>
      </div>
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
            @click="openUploadTask"
          >
            <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
              <path d="M12 5v14M5 12h14" />
            </svg>
            {{ taskActive ? '任务进行中' : '添加资料' }}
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

      <div class="detail-grid">
        <!-- 资料列表 -->
        <section class="panel document-panel">
          <header class="panel-head">
            <h2>资料</h2>
            <span v-if="docTotal" class="panel-count">{{ docTotal }}</span>
          </header>

          <div v-if="documentsLoading" class="documents-loading">正在加载资料…</div>

          <template v-else-if="documents.length">
            <div class="document-table">
              <div class="document-table-head">
                <span>名称</span>
                <span>分块数</span>
                <span>创建时间</span>
                <span>操作</span>
              </div>
              <div v-for="document in documents" :key="document.doc_id" class="document-row">
                <span class="document-name" :title="document.filename">{{ document.filename }}</span>
                <span class="document-chunks">{{ document.chunk_count }}</span>
                <span class="document-created">{{ fmtTime(document.created_at) }}</span>
                <span class="document-action">
                  <button
                    class="document-delete"
                    type="button"
                    :title="taskActive ? '摄入任务进行中，暂不能删除' : '删除资料'"
                    :aria-label="`删除 ${document.filename}`"
                    :disabled="taskActive"
                    @click="removeDocument(document)"
                  >
                    删除
                  </button>
                </span>
              </div>
            </div>
            <footer v-if="docTotal > 0" class="document-pager">
              <n-pagination
                :page="docPage"
                :page-count="docPageCount"
                size="small"
                @update:page="changeDocPage"
              />
            </footer>
          </template>

          <div v-else class="empty-documents">
            <div class="empty-visual" aria-hidden="true">
              <svg viewBox="0 0 24 24" width="30" height="30" fill="none" stroke="currentColor" stroke-width="1.5">
                <path d="M12 16V4M7 9l5-5 5 5" />
                <path d="M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4" />
              </svg>
            </div>
            <h3>{{ docTotal ? `已入库 ${docTotal} 份文档` : '还没有资料' }}</h3>
            <p v-if="docTotal">文档明细正在同步，稍后刷新页面再看。</p>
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

.status-bar {
  display: flex;
  align-items: center;
  gap: 12px;
  margin: 18px 22px;
  padding: 12px 16px;
  border: 1px solid var(--line);
  border-radius: 12px;
  background: var(--paper);
}

.status-dot {
  width: 8px;
  height: 8px;
  flex: 0 0 8px;
  border-radius: 50%;
  background: var(--ink-3);
}

.status-bar.queued .status-dot,
.status-bar.running .status-dot {
  background: var(--accent);
  box-shadow: 0 0 0 3px var(--accent-soft);
}

.status-bar.succeeded .status-dot {
  background: var(--ok);
  box-shadow: 0 0 0 3px var(--ok-soft);
}

.status-bar.partial .status-dot {
  background: #8a5b13;
  box-shadow: 0 0 0 3px rgba(138, 91, 19, 0.14);
}

.status-bar.failed .status-dot,
.status-bar.cancelled .status-dot {
  background: var(--bad);
  box-shadow: 0 0 0 3px var(--bad-soft);
}

.status-copy {
  min-width: 0;
}

.status-line {
  display: flex;
  align-items: baseline;
  gap: 9px;
  flex-wrap: wrap;
}

.status-title {
  font-family: var(--font-display);
  font-size: 15px;
  letter-spacing: -0.01em;
}

.status-stage,
.status-meta {
  color: var(--ink-3);
  font-size: 12.5px;
}

.status-error {
  max-height: 54px;
  margin-top: 4px;
  overflow-y: auto;
  color: var(--bad);
  font-size: 12px;
  line-height: 1.5;
  white-space: pre-wrap;
}

.status-progress {
  flex: 1;
  min-width: 90px;
  height: 5px;
  border-radius: 999px;
  background: var(--line);
  overflow: hidden;
}

.status-progress span {
  display: block;
  height: 100%;
  border-radius: inherit;
  background: var(--accent);
  transition: width 0.3s var(--ease-out);
}

.status-actions {
  display: flex;
  gap: 8px;
  flex-shrink: 0;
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
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 17px 18px 14px;
  border-bottom: 1px solid var(--line);
}

.panel-head h2 {
  font-size: 14px;
  font-weight: 700;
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

.document-table-head,
.document-row {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 90px 130px 64px;
  gap: 16px;
  align-items: center;
  padding: 12px 18px;
  text-align: center;
}

.document-table-head {
  border-bottom: 1px solid var(--line);
  color: var(--ink-3);
  font-size: 12px;
}

.document-row {
  border-bottom: 1px solid var(--line);
  font-size: 13.5px;
}

.document-row:last-child {
  border-bottom: none;
}

.document-name {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--ink);
  font-weight: 600;
}

.document-delete {
  padding: 2px 6px;
  border: none;
  border-radius: 5px;
  background: transparent;
  color: var(--ink-2);
  font-family: inherit;
  font-size: 12.5px;
  cursor: pointer;
  transition: color 0.15s var(--ease-out), background 0.15s var(--ease-out);
}

.document-delete:hover:not(:disabled) {
  color: var(--bad);
  background: var(--bad-soft);
}

.document-delete:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.document-chunks {
  color: var(--ink-2);
  font-family: var(--font-mono);
  font-size: 12.5px;
}

.document-created {
  color: var(--ink-3);
}

.document-pager {
  display: flex;
  justify-content: flex-end;
  padding: 12px 18px 14px;
  border-top: 1px solid var(--line);
}

.hidden-file {
  display: none;
}

/* 任务页是详情区内的整页视图，不用遮罩、不加投影，背景保持原样 */
.task-page {
  display: flex;
  flex-direction: column;
  width: min(760px, 100%);
  margin: 0 auto;
  overflow: hidden;
  border: 1px solid var(--line);
  border-radius: 16px;
  background: var(--surface);
  animation: page-in 0.3s var(--ease-out) both;
}

.task-page-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 16px;
  padding: 20px 22px 16px;
  border-bottom: 1px solid var(--line);
}

.task-kicker {
  display: inline-block;
  margin-bottom: 4px;
  color: var(--ink-3);
  font-size: 12px;
}

.task-page-head h2 {
  font-family: var(--font-display);
  font-size: 20px;
}

.task-page-head p {
  margin-top: 5px;
  color: var(--ink-3);
  font-size: 12.5px;
  line-height: 1.6;
}

.task-page-close {
  flex: 0 0 auto;
  padding: 3px 7px;
  border: none;
  background: transparent;
  color: var(--ink-3);
  font-size: 15px;
  cursor: pointer;
}

.task-page-close:hover:not(:disabled) {
  color: var(--ink);
}

.task-page-close:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

.task-drop {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 7px;
  margin: 16px 22px;
  padding: 26px 16px;
  border: 1px dashed var(--line);
  border-radius: 12px;
  background: var(--paper);
  color: var(--ink-2);
  font-family: inherit;
  cursor: pointer;
  transition: border-color 0.2s var(--ease-out), background 0.2s var(--ease-out), color 0.2s var(--ease-out);
}

.task-drop:hover {
  border-color: var(--accent);
  background: var(--accent-soft);
  color: var(--accent);
}

.task-drop strong {
  font-size: 14px;
}

.task-drop span {
  color: var(--ink-3);
  font-size: 12px;
}

.queue-list {
  min-height: 0;
  margin: 0 22px;
  padding: 0;
  overflow-y: auto;
  list-style: none;
}

.queue-row {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 10px 0;
  border-bottom: 1px solid var(--line);
}

.queue-row:last-child {
  border-bottom: none;
}

.queue-name {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--ink);
  font-size: 13.5px;
}

.queue-size {
  flex: 0 0 auto;
  color: var(--ink-3);
  font-family: var(--font-mono);
  font-size: 11.5px;
}

.queue-del {
  flex: 0 0 auto;
  padding: 3px 6px;
  border: none;
  background: transparent;
  color: var(--ink-3);
  font-size: 13px;
  cursor: pointer;
}

.queue-del:hover:not(:disabled) {
  color: var(--bad);
}

.queue-del:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

.queue-empty {
  margin: 0 22px;
  color: var(--ink-3);
  font-size: 13px;
}

.queue-error {
  margin: 10px 22px 0;
  color: var(--bad);
  font-size: 12.5px;
  line-height: 1.6;
}

.task-running {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 10px;
  min-height: 160px;
  padding: 28px 22px;
  color: var(--ink-2);
  font-size: 13.5px;
}

.task-running-dot {
  width: 8px;
  height: 8px;
  flex: 0 0 8px;
  border-radius: 50%;
  background: var(--accent);
  box-shadow: 0 0 0 3px var(--accent-soft);
  animation: task-pulse 1.2s ease-in-out infinite;
}

@keyframes task-pulse {
  50% {
    opacity: 0.35;
  }
}

.task-page-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-top: auto;
  padding: 16px 22px;
  border-top: 1px solid var(--line);
}

.queue-summary {
  color: var(--ink-3);
  font-family: var(--font-mono);
  font-size: 12px;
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

  .status-bar {
    flex-wrap: wrap;
  }

  .status-progress {
    order: 3;
    flex-basis: 100%;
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

  .document-table-head,
  .document-row {
    grid-template-columns: minmax(0, 1fr) 58px 88px 48px;
    gap: 10px;
    padding-left: 14px;
    padding-right: 14px;
  }

  .status-bar {
    margin: 14px;
  }

  .task-page-head,
  .task-page-foot {
    padding-left: 14px;
    padding-right: 14px;
  }

  .task-drop,
  .queue-list,
  .queue-empty,
  .queue-error {
    margin-left: 14px;
    margin-right: 14px;
  }
}
</style>
