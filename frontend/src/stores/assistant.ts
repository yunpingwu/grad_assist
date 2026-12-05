/* ============================================================
   问答助手 store：全局会话列表（左侧栏历史对话）
   - 会话列表只来自后端 /assistant/sessions，按最近更新时间倒序
   - 新对话首轮完成后由 ChatView 触发 refresh；删除后本地同步
   ============================================================ */

import { computed, ref } from 'vue'
import { defineStore } from 'pinia'
import { deleteSession, listSessions } from '../api/chat'
import type { SessionInfo } from '../api/types'

export const useAssistantStore = defineStore('assistant', () => {
  const sessions = ref<SessionInfo[]>([])
  const loading = ref(false)
  const error = ref('')
  const initialized = ref(false)
  let pending: Promise<void> | null = null

  /** 最近更新在前；后端已排序，这里只做一次稳妥兜底 */
  const sortedSessions = computed(() =>
    [...sessions.value].sort((a, b) => (b.updated_at || '').localeCompare(a.updated_at || '')),
  )

  async function refresh(): Promise<void> {
    if (pending) return pending
    loading.value = true
    error.value = ''
    pending = (async () => {
      sessions.value = await listSessions()
      initialized.value = true
    })()
      .catch((err) => {
        error.value = (err as Error).message
      })
      .finally(() => {
        loading.value = false
        pending = null
      })
    return pending
  }

  async function ensure(): Promise<void> {
    if (!initialized.value) await refresh()
  }

  async function remove(sessionId: string): Promise<void> {
    await deleteSession(sessionId)
    sessions.value = sessions.value.filter((item) => item.session_id !== sessionId)
  }

  function byId(sessionId: string): SessionInfo | undefined {
    return sessions.value.find((item) => item.session_id === sessionId)
  }

  function reset(): void {
    sessions.value = []
    initialized.value = false
    error.value = ''
  }

  return {
    sessions,
    sortedSessions,
    loading,
    error,
    initialized,
    refresh,
    ensure,
    remove,
    byId,
    reset,
  }
})
