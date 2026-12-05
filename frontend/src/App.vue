<script setup lang="ts">
/** 根组件：左侧工作台导航 + 路由出口；登录页不显示侧栏 */
import { computed, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { NConfigProvider, NDialogProvider, NMessageProvider } from 'naive-ui'
import { useAssistantStore } from './stores/assistant'
import { useAuthStore } from './stores/auth'
import { appTheme } from './theme/naive'

const auth = useAuthStore()
const assistant = useAssistantStore()
const route = useRoute()
const router = useRouter()
const sidebarOpen = ref(false)

const showShell = computed(() => route.name !== 'login' && auth.isAuthenticated)

const userInitial = computed(() => {
  const name = auth.displayName.trim()
  return name ? name.slice(0, 1).toUpperCase() : 'U'
})

watch(
  () => route.fullPath,
  () => {
    sidebarOpen.value = false
  },
)

/** 登录态就绪后拉取全局会话列表；退出登录时清空，避免切账号串数据。 */
watch(
  () => [showShell.value, auth.user?.id] as const,
  ([visible, userId]) => {
    if (visible && userId) void assistant.refresh()
    else assistant.reset()
  },
  { immediate: true },
)

/** 新对话：始终进入空白对话；知识库在输入框里选。 */
function startNewChat(): void {
  void router.push({ name: 'chat', query: { new: String(Date.now()) } })
}

/** 打开历史对话：URL 带 session，ChatView 负责加载消息与范围。 */
function openSession(sessionId: string): void {
  if (route.name === 'chat' && route.query.session === sessionId) return
  void router.push({ name: 'chat', query: { session: sessionId } })
}

function isActiveSession(sessionId: string): boolean {
  return route.name === 'chat' && route.query.session === sessionId
}

/** 删除历史对话；若删的是当前会话则回到空白对话。 */
async function removeSession(sessionId: string): Promise<void> {
  const active = isActiveSession(sessionId)
  try {
    await assistant.remove(sessionId)
    if (active) startNewChat()
  } catch (err) {
    console.error('删除会话失败', err)
  }
}

/** 侧栏时间：今天显示 HH:MM，跨天显示 MM-DD。 */
function fmtTime(iso: string | undefined): string {
  if (!iso) return ''
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return ''
  const pad = (n: number): string => String(n).padStart(2, '0')
  const sameDay = date.toDateString() === new Date().toDateString()
  return sameDay
    ? `${pad(date.getHours())}:${pad(date.getMinutes())}`
    : `${pad(date.getMonth() + 1)}-${pad(date.getDate())}`
}

async function handleLogout(): Promise<void> {
  await auth.logout()
  await router.push({ name: 'login' })
}
</script>

<template>
  <n-config-provider :theme-overrides="appTheme">
    <n-message-provider>
      <n-dialog-provider>
        <div class="app" :class="{ 'no-shell': !showShell, 'with-shell': showShell }">
          <button
            v-if="showShell"
            class="mobile-menu"
            type="button"
            :aria-label="sidebarOpen ? '关闭导航' : '打开导航'"
            @click="sidebarOpen = !sidebarOpen"
          >
            {{ sidebarOpen ? '✕' : '☰' }}
          </button>

          <aside v-if="showShell" class="sidebar" :class="{ open: sidebarOpen }" aria-label="工作台导航">
            <router-link class="brand" to="/knowledge">
              <span class="brand-glyph" aria-hidden="true">G</span>
              <span class="brand-copy">
                <strong>GradAssist</strong>
                <small>知识工作台</small>
              </span>
            </router-link>

            <nav class="side-top" aria-label="主导航">
              <button
                class="nav-row nav-action"
                :class="{ active: route.name === 'chat' && !route.query.session }"
                type="button"
                title="开始新对话"
                @click="startNewChat"
              >
                <svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true">
                  <path d="M12 5v14M5 12h14" />
                </svg>
                <span>新对话</span>
              </button>
              <router-link
                class="nav-row"
                to="/knowledge"
                :class="{ active: route.name === 'knowledge' || route.name === 'knowledge-detail' }"
              >
                <svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true">
                  <path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v16H6.5A2.5 2.5 0 0 0 4 21.5z" />
                  <path d="M4 5.5v16M8 7h8M8 11h5" />
                </svg>
                <span>知识库</span>
              </router-link>
            </nav>

            <section class="side-history" aria-label="最近对话">
              <div class="side-history-head">
                <span>最近对话</span>
                <span v-if="assistant.loading" class="side-history-state">刷新中</span>
              </div>
              <p v-if="assistant.error" class="side-history-empty">{{ assistant.error }}</p>
              <p v-else-if="assistant.loading && !assistant.sessions.length" class="side-history-empty">加载中…</p>
              <p v-else-if="!assistant.sessions.length" class="side-history-empty">还没有对话，点「新对话」开始</p>
              <ul v-else class="side-history-list">
                <li v-for="item in assistant.sortedSessions" :key="item.session_id" class="history-item">
                  <button
                    type="button"
                    class="history-row"
                    :class="{ active: isActiveSession(item.session_id) }"
                    :title="item.title"
                    @click="openSession(item.session_id)"
                  >
                    <span class="history-title">{{ item.title || '新对话' }}</span>
                    <span class="history-meta">
                      <span class="history-kb" :class="{ muted: !item.kb_name }">{{ item.kb_name || '简单对话' }}</span>
                      <span class="history-time">{{ fmtTime(item.updated_at) }}</span>
                    </span>
                  </button>
                  <n-popconfirm @positive-click="removeSession(item.session_id)">
                    <template #trigger>
                      <button class="history-del" type="button" title="删除对话" aria-label="删除对话">×</button>
                    </template>
                    删除这个对话？
                  </n-popconfirm>
                </li>
              </ul>
            </section>

            <footer class="side-foot">
              <div class="user">
                <span class="avatar">{{ userInitial }}</span>
                <span class="user-copy">
                  <strong :title="auth.user?.email">{{ auth.displayName }}</strong>
                  <small>{{ auth.user?.email }}</small>
                </span>
                <button class="logout-btn" type="button" @click="handleLogout">退出</button>
              </div>
            </footer>
          </aside>

          <div v-if="showShell && sidebarOpen" class="sidebar-mask" aria-hidden="true" @click="sidebarOpen = false" />

          <main class="app-main">
            <router-view />
          </main>
        </div>
      </n-dialog-provider>
    </n-message-provider>
  </n-config-provider>
</template>

<style scoped>
.app {
  display: flex;
  min-height: 100vh;
  background: var(--bg);
}

.app.no-shell {
  flex-direction: column;
  min-height: 100vh;
}

.sidebar {
  position: sticky;
  top: 0;
  z-index: 20;
  display: flex;
  flex-direction: column;
  width: 248px;
  height: 100vh;
  flex: 0 0 248px;
  padding: 14px 12px 12px;
  border-right: 1px solid var(--line);
  background: var(--sidebar);
}

.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 6px 8px 14px;
  border-radius: 9px;
}

.brand:hover {
  background: rgba(0, 0, 0, 0.03);
}

.brand-glyph {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 32px;
  height: 32px;
  flex: 0 0 32px;
  border-radius: 9px;
  background: linear-gradient(145deg, var(--accent), #3b82f6);
  color: #fff;
  font-family: var(--font-display);
  font-size: 17px;
  font-weight: 800;
  box-shadow: inset 0 -6px 12px rgba(0, 0, 0, 0.14);
}

.brand-copy {
  display: flex;
  flex-direction: column;
  min-width: 0;
}

.brand-copy strong {
  font-family: var(--font-display);
  font-size: 15px;
  letter-spacing: -0.01em;
}

.brand-copy small {
  margin-top: 1px;
  color: var(--ink-3);
  font-size: 11px;
  letter-spacing: 0.04em;
}

.side-top {
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding: 4px 0 10px;
  border-bottom: 1px solid var(--line);
}

.nav-row {
  display: flex;
  align-items: center;
  gap: 9px;
  width: 100%;
  padding: 8px 9px;
  border: none;
  border-radius: 7px;
  background: transparent;
  color: var(--ink-2);
  font-family: inherit;
  font-size: 13.5px;
  font-weight: 600;
  text-align: left;
}

.nav-action {
  cursor: pointer;
}

.nav-row:hover {
  background: rgba(0, 0, 0, 0.035);
  color: var(--ink);
}

.nav-row.active {
  background: var(--surface);
  color: var(--ink);
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
}

.nav-row.active svg {
  color: var(--accent);
}

.side-history {
  display: flex;
  flex: 1;
  flex-direction: column;
  min-height: 0;
  padding: 10px 2px 6px;
}

.side-history-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 7px 6px;
  color: var(--ink-3);
  font-family: var(--font-body);
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.06em;
}

.side-history-state {
  font-weight: 400;
  letter-spacing: 0;
}

.side-history-empty {
  margin: 2px 7px;
  color: var(--ink-3);
  font-family: var(--font-body);
  font-size: 12px;
  line-height: 1.5;
}

.side-history-list {
  min-height: 0;
  margin: 0;
  padding: 0;
  overflow-y: auto;
  list-style: none;
}

.history-item {
  position: relative;
}

.history-row {
  display: flex;
  flex-direction: column;
  gap: 3px;
  width: 100%;
  padding: 7px 28px 7px 8px;
  border: none;
  border-radius: 7px;
  background: transparent;
  color: var(--ink-2);
  font-family: inherit;
  text-align: left;
}

.history-row:hover,
.history-row.active {
  background: var(--surface);
  color: var(--ink);
}

.history-row.active {
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
}

.history-title {
  overflow: hidden;
  font-size: 12.5px;
  font-weight: 600;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.history-meta {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  color: var(--ink-3);
  font-family: var(--font-body);
  font-size: 11px;
}

.history-kb {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.history-kb.muted {
  opacity: 0.7;
}

.history-time {
  flex: 0 0 auto;
}

.history-del {
  position: absolute;
  top: 50%;
  right: 5px;
  display: none;
  width: 20px;
  height: 20px;
  border: none;
  border-radius: 5px;
  background: transparent;
  color: var(--ink-3);
  font-size: 15px;
  line-height: 1;
  transform: translateY(-50%);
  cursor: pointer;
}

.history-item:hover .history-del {
  display: block;
}

.history-del:hover {
  background: rgba(0, 0, 0, 0.06);
  color: var(--ink);
}

.side-foot {
  margin-top: auto;
  padding-top: 12px;
  border-top: 1px solid var(--line);
  font-family: var(--font-body);
}

.user {
  display: flex;
  align-items: center;
  gap: 9px;
  padding: 5px 8px;
}

.avatar {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 30px;
  height: 30px;
  flex: 0 0 30px;
  border-radius: 50%;
  background: var(--accent-soft);
  color: var(--accent);
  font-family: var(--font-display);
  font-size: 12px;
  font-weight: 700;
}

.user-copy {
  display: flex;
  flex: 1;
  flex-direction: column;
  min-width: 0;
}

.user-copy strong,
.user-copy small {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.user-copy strong {
  color: var(--ink);
  font-family: var(--font-display);
  font-size: 13px;
  font-weight: 600;
}

.user-copy small {
  margin-top: 2px;
  color: var(--ink-3);
  font-size: 11px;
}

.logout-btn {
  flex: none;
  padding: 4px 5px;
  border: none;
  border-radius: 5px;
  background: transparent;
  color: var(--ink-3);
  font-family: var(--font-body);
  font-size: 11.5px;
}

.logout-btn:hover {
  background: var(--paper-deep);
  color: var(--ink);
}

.app-main {
  display: flex;
  flex-direction: column;
  flex: 1;
  min-width: 0;
  min-height: 0;
  overflow: auto;
  background: var(--bg);
}

.mobile-menu {
  display: none;
}

.sidebar-mask {
  display: none;
}

@media (max-width: 900px) {
  .mobile-menu {
    position: fixed;
    top: 12px;
    left: 12px;
    z-index: 40;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 34px;
    height: 34px;
    border: 1px solid var(--line);
    border-radius: 8px;
    background: var(--surface);
    color: var(--ink);
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.06);
  }

  .sidebar {
    position: fixed;
    left: 0;
    top: 0;
    z-index: 50;
    transform: translateX(-100%);
    transition: transform 0.22s var(--ease-out);
    box-shadow: 20px 0 50px rgba(0, 0, 0, 0.1);
  }

  .sidebar.open {
    transform: none;
  }

  .sidebar-mask {
    position: fixed;
    inset: 0;
    z-index: 45;
    display: block;
    background: rgba(17, 17, 22, 0.28);
  }

  .app-main {
    width: 100%;
  }

  /* 给固定定位的移动端菜单留出空间，避免压住页面标题/返回按钮 */
  .app.with-shell .app-main {
    padding-top: 46px;
  }
}

/* 对话页锁定视口时，侧栏与内容区各自滚动；与 ChatView 的 global 规则配合 */
:global(body.chat-locked) .app-main {
  overflow: hidden;
}

:global(body.chat-locked) .sidebar {
  height: 100vh;
}
</style>
