/* ============================================================
   知识库 store：只来自后端 /knowledge-bases（按登录用户隔离）
   - 没有本地存储、旧教材映射或匿名回退；新逻辑统一走 PG 元数据
   - 列表带文档数/chunk 数，创建/删除/重命名直接调接口
   ============================================================ */

import { computed, ref } from 'vue'
import { defineStore } from 'pinia'
import * as knowledgeApi from '../api/knowledge'
import type { KnowledgeBaseInfo } from '../api/types'

export interface KnowledgeBase {
  id: string
  name: string
  description: string
  status: string
  documentCount: number
  createdAt: string
  updatedAt: string
}

function nowIso(): string {
  return new Date().toISOString()
}

/** 接口条目 → 前端 KB 对象；知识库列表页也用它映射分页结果 */
export function toKnowledgeBase(info: KnowledgeBaseInfo): KnowledgeBase {
  return {
    id: info.id,
    name: info.name,
    description: info.description,
    status: info.status,
    documentCount: info.document_count,
    createdAt: info.created_at || nowIso(),
    updatedAt: info.updated_at || info.created_at || nowIso(),
  }
}

export const useKnowledgeStore = defineStore('knowledge', () => {
  const bases = ref<KnowledgeBase[]>([])
  const loading = ref(false)
  /** 当前数据属于哪个用户；切换账号时重新加载，避免串数据 */
  const loadedUserId = ref<number | null>(null)
  const initialized = ref(false)
  /** 并发刷新共享同一个请求 */
  let refreshPromise: Promise<void> | null = null

  const sortedBases = computed(() =>
    [...bases.value].sort((a, b) => b.updatedAt.localeCompare(a.updatedAt)),
  )

  const totalDocuments = computed(() => bases.value.reduce((sum, kb) => sum + kb.documentCount, 0))

  /** 重新拉取当前用户的知识库；失败会抛出，由调用方展示错误 */
  async function refresh(): Promise<void> {
    if (refreshPromise) return refreshPromise
    refreshPromise = (async () => {
      // 全局缓存保留全量（对话选库、详情 byId 都依赖它）；用户配额是 20，100 足够覆盖
      const page = await knowledgeApi.listKnowledgeBases(1, 100)
      bases.value = page.items.map(toKnowledgeBase)
    })().finally(() => {
      refreshPromise = null
    })
    return refreshPromise
  }

  /** 登录态确定后调用；同一用户重复调用不会重复拉取 */
  async function load(userId: number): Promise<void> {
    if (loadedUserId.value === userId && initialized.value) return
    loadedUserId.value = userId
    bases.value = []
    loading.value = true
    try {
      await refresh()
      initialized.value = true
    } finally {
      loading.value = false
    }
  }

  async function create(name: string, description: string): Promise<KnowledgeBase> {
    const kb = toKnowledgeBase(await knowledgeApi.createKnowledgeBase(name, description))
    bases.value = [kb, ...bases.value.filter((item) => item.id !== kb.id)]
    return kb
  }

  async function remove(id: string): Promise<void> {
    await knowledgeApi.deleteKnowledgeBase(id)
    bases.value = bases.value.filter((item) => item.id !== id)
  }

  async function rename(id: string, name: string, description: string): Promise<void> {
    const updated = toKnowledgeBase(await knowledgeApi.updateKnowledgeBase(id, { name, description }))
    bases.value = bases.value.map((item) => (item.id === id ? updated : item))
  }

  function byId(id: string): KnowledgeBase | undefined {
    return bases.value.find((kb) => kb.id === id)
  }

  return {
    bases,
    loading,
    sortedBases,
    totalDocuments,
    load,
    refresh,
    create,
    remove,
    rename,
    byId,
  }
})
