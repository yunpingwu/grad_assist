<script setup lang="ts">
/**
 * 知识库首页（登录后默认页）
 * - 左侧全局导航在 App.vue，这里只负责内容区
 * - 知识库只来自 PG /knowledge-bases；新建/删除/重命名走真实接口
 * - 进入知识库：详情页负责上传与资料管理；对话在 /chat 里选库
 */
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useDialog, useMessage } from 'naive-ui'
import { listKnowledgeBases } from '../api/knowledge'
import { toKnowledgeBase, useKnowledgeStore } from '../stores/knowledge'
import type { KnowledgeBase } from '../stores/knowledge'
import { kbIconColor } from '../utils/colors'

const router = useRouter()
const route = useRoute()
const knowledge = useKnowledgeStore()
const dialog = useDialog()
const message = useMessage()

/** 知识库列表每页 8 个；搜索走后端分页，避免只过滤当前页 */
const PAGE_SIZE = 8
const loading = ref(true)
const loadError = ref('')
const query = ref('')
const bases = ref<KnowledgeBase[]>([])
const page = ref(1)
const total = ref(0)
const totalDocuments = ref(0)
const pageCount = computed(() => Math.max(1, Math.ceil(total.value / PAGE_SIZE)))
let searchTimer: number | undefined
/** 搜索/翻页请求序号：只认最后一次响应，避免慢请求覆盖新结果 */
let requestSeq = 0

/** 新建弹层 */
const showCreate = ref(false)
const newName = ref('')
const newDescription = ref('')
const formError = ref('')

function initialOf(kb: KnowledgeBase): string {
  return kb.name.trim().slice(0, 1).toUpperCase() || 'K'
}

function fmtDate(iso: string): string {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return ''
  return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`
}

function openCreate(): void {
  newName.value = ''
  newDescription.value = ''
  formError.value = ''
  showCreate.value = true
}

function closeCreate(): void {
  showCreate.value = false
}

async function submitCreate(): Promise<void> {
  const name = newName.value.trim()
  if (!name) {
    formError.value = '请输入知识库名称'
    return
  }
  try {
    const kb = await knowledge.create(name, newDescription.value.trim())
    showCreate.value = false
    message.success('知识库已创建')
    void router.push({ name: 'knowledge-detail', params: { id: kb.id } })
  } catch (err) {
    formError.value = (err as Error).message
  }
}

function openKb(kb: KnowledgeBase): void {
  void router.push({ name: 'knowledge-detail', params: { id: kb.id } })
}

function removeKb(kb: KnowledgeBase): void {
  dialog.warning({
    title: '删除知识库',
    content: `确定删除「${kb.name}」吗？此操作不可恢复。`,
    positiveText: '删除',
    negativeText: '取消',
    onPositiveClick: async () => {
      try {
        await knowledge.remove(kb.id)
        message.success('知识库已删除')
        // 删除最后一页的最后一项时后端会把页码夹回上一页
        await loadPage(page.value)
      } catch (err) {
        message.error((err as Error).message)
      }
    },
  })
}

/** 按当前搜索词拉一页；后端会夹紧越界页码 */
async function loadPage(targetPage: number = page.value): Promise<void> {
  const seq = ++requestSeq
  loading.value = true
  loadError.value = ''
  try {
    const result = await listKnowledgeBases(targetPage, PAGE_SIZE, query.value.trim())
    if (seq !== requestSeq) return
    bases.value = result.items.map(toKnowledgeBase)
    total.value = result.total
    totalDocuments.value = result.total_documents
    page.value = result.page
  } catch (err) {
    if (seq === requestSeq) loadError.value = (err as Error).message
  } finally {
    if (seq === requestSeq) loading.value = false
  }
}

function changePage(next: number): void {
  if (next === page.value) return
  void loadPage(next)
}

/** 搜索防抖：停止输入 250ms 后回到第一页重新查 */
watch(query, () => {
  window.clearTimeout(searchTimer)
  searchTimer = window.setTimeout(() => {
    void loadPage(1)
  }, 250)
})

watch(
  () => [route.query.create, route.query.t],
  ([create]) => {
    if (create === '1') openCreate()
  },
  { immediate: true },
)

onMounted(() => {
  void loadPage(1)
})

onBeforeUnmount(() => {
  window.clearTimeout(searchTimer)
})
</script>

<template>
  <main class="knowledge-page">
    <header class="page-head">
      <div class="head-copy">
        <h1 class="page-title">知识库</h1>
        <p class="page-sub">把教材、文档和资料整理成可以持续对话的知识空间。</p>
      </div>
      <div class="head-actions">
        <label class="search">
          <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
            <circle cx="11" cy="11" r="7" />
            <path d="m20 20-3.2-3.2" />
          </svg>
          <input v-model="query" type="search" placeholder="搜索知识库" aria-label="搜索知识库" />
        </label>
        <button class="primary-btn" type="button" @click="openCreate">
          <span aria-hidden="true">＋</span>
          新建知识库
        </button>
      </div>
    </header>

    <section class="stats" aria-label="知识库概览">
      <div class="stat">
        <span class="stat-label">知识库</span>
        <strong class="stat-value">{{ total }}</strong>
      </div>
      <div class="stat">
        <span class="stat-label">文档</span>
        <strong class="stat-value">{{ totalDocuments }}</strong>
      </div>
    </section>

    <section class="section-head">
      <div>
        <h2 class="section-title">全部知识库</h2>
        <p v-if="query" class="section-sub">“{{ query }}” 的搜索结果</p>
      </div>
      <span class="section-count">{{ query ? `${total} 个匹配` : `${total} 个` }}</span>
    </section>

    <p v-if="loadError" class="notice">
      知识库列表暂时不可用（{{ loadError }}）。
    </p>

    <section v-if="loading && !bases.length" class="grid" aria-label="加载中">
      <div v-for="i in 6" :key="i" class="kb-card skeleton" aria-hidden="true">
        <span class="skeleton-icon" />
        <span class="skeleton-line wide" />
        <span class="skeleton-line" />
        <span class="skeleton-line short" />
      </div>
    </section>

    <section v-else-if="!bases.length" class="empty">
      <div class="empty-icon" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" stroke-width="1.6">
          <path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v16H6.5A2.5 2.5 0 0 0 4 21.5z" />
          <path d="M4 5.5v16M8 7h8M8 11h5" />
        </svg>
      </div>
      <h2 class="empty-title">{{ query ? '没有匹配的知识库' : '还没有知识库' }}</h2>
      <p class="empty-desc">
        {{ query ? '换个关键词试试。' : '创建第一个知识库，后续可以把教材和文档放进来。' }}
      </p>
      <button v-if="!query" class="primary-btn" type="button" @click="openCreate">
        <span aria-hidden="true">＋</span>
        新建知识库
      </button>
      <button v-else class="ghost-btn" type="button" @click="query = ''">清空搜索</button>
    </section>

    <section v-else class="grid" aria-label="知识库列表">
      <article
        v-for="kb in bases"
        :key="kb.id"
        class="kb-card"
        role="button"
        tabindex="0"
        @click="openKb(kb)"
        @keydown.enter="openKb(kb)"
      >
        <div class="card-top">
          <span class="kb-icon" :style="{ background: kbIconColor(kb.id) }">{{ initialOf(kb) }}</span>
          <span class="kb-type">{{ kb.status === 'active' ? '知识库' : kb.status }}</span>
          <button
            class="icon-btn card-menu"
            type="button"
            title="删除知识库"
            aria-label="删除知识库"
            @click.stop="removeKb(kb)"
          >
            <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2">
              <path d="M3 6h18M8 6V4h8v2M6 6l1 15h10l1-15M10 11v6M14 11v6" />
            </svg>
          </button>
        </div>

        <h3 class="kb-name" :title="kb.name">{{ kb.name }}</h3>
        <p class="kb-desc">{{ kb.description || '还没有描述。' }}</p>

        <footer class="kb-foot">
          <span>{{ kb.documentCount }} 份文档</span>
          <span class="kb-date">{{ fmtDate(kb.updatedAt) }}</span>
        </footer>
      </article>

      <button class="kb-card create-card" type="button" @click="openCreate">
        <span class="create-plus" aria-hidden="true">＋</span>
        <span class="create-title">新建知识库</span>
        <span class="create-desc">给一个新主题留出空间</span>
      </button>
    </section>

    <footer v-if="total > 0" class="list-pager">
      <n-pagination
        :page="page"
        :page-count="pageCount"
        @update:page="changePage"
      />
    </footer>

    <Teleport to="body">
      <div v-if="showCreate" class="modal-backdrop" @click.self="closeCreate">
        <form class="create-modal" @submit.prevent="submitCreate">
          <header class="modal-head">
            <div>
              <p class="eyebrow">NEW KNOWLEDGE BASE</p>
              <h2>新建知识库</h2>
            </div>
            <button class="icon-btn" type="button" aria-label="关闭" @click="closeCreate">✕</button>
          </header>

          <label class="field">
            <span>名称</span>
            <input v-model="newName" type="text" maxlength="60" placeholder="如：研究生课程资料" autofocus />
          </label>
          <label class="field">
            <span>描述（可选）</span>
            <textarea
              v-model="newDescription"
              rows="3"
              maxlength="200"
              placeholder="这个知识库准备放什么内容？"
            />
          </label>
          <p v-if="formError" class="form-error">{{ formError }}</p>
          <p class="form-hint">创建后可在详情页查看资料；上传接口正在接入。</p>

          <footer class="modal-actions">
            <button class="ghost-btn" type="button" @click="closeCreate">取消</button>
            <button class="primary-btn" type="submit">创建</button>
          </footer>
        </form>
      </div>
    </Teleport>
  </main>
</template>

<style scoped>
.knowledge-page {
  flex: 1;
  width: min(1180px, 100%);
  margin: 0 auto;
  padding: 44px clamp(24px, 4vw, 56px) 72px;
  animation: page-in 0.45s var(--ease-out) both;
}

.page-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 28px;
  margin-bottom: 32px;
}

.eyebrow {
  font-family: var(--font-mono);
  font-size: 12px;
  letter-spacing: 0.18em;
  color: var(--accent);
  margin-bottom: 10px;
}

.page-title {
  font-family: var(--font-display);
  font-size: clamp(2.1rem, 4.2vw, 2.8rem);
  line-height: 1.15;
  letter-spacing: -0.03em;
}

.page-sub {
  margin-top: 10px;
  color: var(--ink-2);
  font-size: 15px;
  line-height: 1.7;
}

.head-actions {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-shrink: 0;
}

.search {
  display: flex;
  align-items: center;
  gap: 8px;
  width: 220px;
  height: 38px;
  padding: 0 12px;
  border: 1px solid var(--line);
  border-radius: 9px;
  background: var(--surface);
  color: var(--ink-3);
  transition: border-color 0.2s var(--ease-out), box-shadow 0.2s var(--ease-out);
}

.search:focus-within {
  border-color: var(--accent);
  box-shadow: 0 0 0 3px var(--accent-soft);
}

.search input {
  width: 100%;
  border: none;
  outline: none;
  background: transparent;
  font-size: 14px;
  color: var(--ink);
}

.primary-btn,
.ghost-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  height: 38px;
  padding: 0 16px;
  border-radius: 9px;
  font-size: 14px;
  font-weight: 600;
  transition: background 0.2s var(--ease-out), border-color 0.2s var(--ease-out), transform 0.2s var(--ease-out);
}

.primary-btn {
  border: 1px solid var(--accent);
  background: var(--accent);
  color: #fff;
}

.primary-btn:hover {
  background: var(--accent-deep);
  border-color: var(--accent-deep);
  transform: translateY(-1px);
}

.ghost-btn {
  border: 1px solid var(--line);
  background: var(--surface);
  color: var(--ink-2);
}

.ghost-btn:hover {
  border-color: var(--ink-3);
  color: var(--ink);
}

.stats {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  border: 1px solid var(--line);
  border-radius: 12px;
  background: var(--surface);
  margin-bottom: 40px;
  overflow: hidden;
}

.stat {
  padding: 17px 20px;
  border-right: 1px solid var(--line);
}

.stat:last-child {
  border-right: none;
}

.stat-label {
  display: block;
  color: var(--ink-3);
  font-size: 13px;
  margin-bottom: 6px;
}

.stat-value {
  font-family: var(--font-display);
  font-size: 23px;
  line-height: 1.2;
  letter-spacing: -0.02em;
}

.section-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 16px;
  margin-bottom: 18px;
}

.section-title {
  font-size: 17px;
  font-weight: 700;
}

.section-sub {
  margin-top: 5px;
  color: var(--ink-3);
  font-size: 13px;
}

.section-count {
  font-family: var(--font-mono);
  font-size: 13px;
  color: var(--ink-3);
}

.notice {
  margin-bottom: 16px;
  padding: 10px 14px;
  border: 1px solid var(--warning-line, #f0d7ad);
  border-radius: 9px;
  background: #fffaf0;
  color: #8a5b13;
  font-size: 13px;
}

.grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(248px, 1fr));
  gap: 16px;
}

.list-pager {
  display: flex;
  justify-content: flex-end;
  margin-top: 24px;
}

.kb-card {
  position: relative;
  display: flex;
  flex-direction: column;
  min-height: 188px;
  padding: 18px;
  border: 1px solid var(--line);
  border-radius: 12px;
  background: var(--surface);
  text-align: left;
  cursor: pointer;
  transition: border-color 0.2s var(--ease-out), box-shadow 0.2s var(--ease-out), transform 0.2s var(--ease-out);
}

.kb-card:hover {
  border-color: #d5d5dc;
  box-shadow: 0 12px 28px -18px rgba(20, 20, 30, 0.28);
  transform: translateY(-2px);
}

.card-top {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 15px;
}

.kb-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 38px;
  height: 38px;
  border-radius: 10px;
  color: #fff;
  font-size: 18px;
  font-weight: 700;
  box-shadow: inset 0 -8px 16px rgba(0, 0, 0, 0.14);
}

.kb-type {
  padding: 3px 8px;
  border-radius: 999px;
  font-size: 12px;
  line-height: 1.4;
}

.card-menu {
  margin-left: auto;
  opacity: 0;
}

.kb-card:hover .card-menu,
.card-menu:focus-visible {
  opacity: 1;
}

.icon-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  border: none;
  border-radius: 7px;
  background: transparent;
  color: var(--ink-3);
}

.icon-btn:hover {
  background: var(--paper-deep);
  color: var(--ink);
}

.kb-name {
  font-size: 16px;
  font-weight: 700;
  line-height: 1.5;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.kb-desc {
  margin-top: 6px;
  color: var(--ink-2);
  font-size: 13.5px;
  line-height: 1.65;
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
}

.kb-foot {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-top: auto;
  padding-top: 18px;
  color: var(--ink-3);
  font-size: 12.5px;
}

.dot {
  opacity: 0.6;
}

.kb-date {
  margin-left: auto;
  font-family: var(--font-mono);
  font-size: 11.5px;
}

.create-card {
  align-items: center;
  justify-content: center;
  border-style: dashed;
  background: var(--paper);
  color: var(--ink-2);
}

.create-plus {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 36px;
  height: 36px;
  margin-bottom: 10px;
  border: 1px solid var(--line);
  border-radius: 50%;
  background: var(--surface);
  font-size: 20px;
}

.create-title {
  font-size: 14px;
  font-weight: 600;
  color: var(--ink);
}

.create-desc {
  margin-top: 4px;
  font-size: 12.5px;
  color: var(--ink-3);
}

.empty {
  padding: 64px 20px;
  border: 1px dashed var(--line);
  border-radius: 14px;
  text-align: center;
}

.empty-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 54px;
  height: 54px;
  border-radius: 14px;
  background: var(--accent-soft);
  color: var(--accent);
}

.empty-title {
  margin-top: 16px;
  font-size: 19px;
}

.empty-desc {
  margin: 8px auto 20px;
  max-width: 42ch;
  color: var(--ink-2);
  font-size: 14px;
  line-height: 1.7;
}

/* 骨架屏 */
.skeleton {
  pointer-events: none;
}

.skeleton-icon,
.skeleton-line {
  display: block;
  background: var(--paper-deep);
  border-radius: 6px;
  animation: pulse 1.2s ease-in-out infinite;
}

.skeleton-icon {
  width: 38px;
  height: 38px;
  border-radius: 10px;
  margin-bottom: 16px;
}

.skeleton-line {
  height: 10px;
  width: 72%;
  margin-bottom: 9px;
}

.skeleton-line.wide {
  width: 48%;
  height: 14px;
}

.skeleton-line.short {
  width: 36%;
}

/* 新建弹层 */
.modal-backdrop {
  position: fixed;
  inset: 0;
  z-index: 1000;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 20px;
  background: rgba(17, 17, 22, 0.34);
  backdrop-filter: blur(3px);
  animation: fade-in 0.16s ease-out both;
}

.create-modal {
  width: min(460px, 100%);
  padding: 24px;
  border: 1px solid var(--line);
  border-radius: 14px;
  background: var(--surface);
  box-shadow: 0 24px 70px -20px rgba(17, 17, 22, 0.38);
  animation: modal-in 0.22s var(--ease-out) both;
}

.modal-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  margin-bottom: 22px;
}

.modal-head h2 {
  font-size: 21px;
  letter-spacing: -0.02em;
}

.field {
  display: block;
  margin-bottom: 16px;
}

.field > span {
  display: block;
  margin-bottom: 7px;
  color: var(--ink-2);
  font-size: 13px;
  font-weight: 600;
}

.field input,
.field textarea {
  width: 100%;
  padding: 10px 12px;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: var(--surface);
  color: var(--ink);
  font-family: inherit;
  font-size: 14px;
  outline: none;
  resize: vertical;
  transition: border-color 0.2s var(--ease-out), box-shadow 0.2s var(--ease-out);
}

.field input:focus,
.field textarea:focus {
  border-color: var(--accent);
  box-shadow: 0 0 0 3px var(--accent-soft);
}

.form-error {
  margin-bottom: 10px;
  color: var(--bad);
  font-size: 13px;
}

.form-hint {
  color: var(--ink-3);
  font-size: 12.5px;
  line-height: 1.6;
}

.modal-actions {
  display: flex;
  justify-content: flex-end;
  gap: 10px;
  margin-top: 22px;
}

@keyframes page-in {
  from {
    opacity: 0;
    transform: translateY(10px);
  }
  to {
    opacity: 1;
    transform: none;
  }
}

@keyframes fade-in {
  from {
    opacity: 0;
  }
}

@keyframes modal-in {
  from {
    opacity: 0;
    transform: translateY(8px) scale(0.985);
  }
}

@keyframes pulse {
  0%,
  100% {
    opacity: 1;
  }
  50% {
    opacity: 0.45;
  }
}

@media (max-width: 900px) {
  .page-head {
    align-items: flex-start;
    flex-direction: column;
  }

  .head-actions {
    width: 100%;
  }

  .search {
    flex: 1;
    width: auto;
  }

}

@media (max-width: 560px) {
  .knowledge-page {
    padding: 28px 18px 56px;
  }

  .grid {
    grid-template-columns: 1fr;
  }

  .head-actions {
    flex-wrap: wrap;
  }

  .search {
    width: 100%;
    flex-basis: 100%;
  }
}
</style>
