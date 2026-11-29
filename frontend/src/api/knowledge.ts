/* ============================================================
   API 层：知识库元数据
   - CRUD 走共享 axios 实例（自动带 session cookie + CSRF）
   - 文档明细走 /knowledge-bases/{id}/documents（文件名 + 分块数）
   - 后端按 auth.users.id 隔离，别人的 kb_id 统一 404
   ============================================================ */

import type { IngestionTaskInfo, KnowledgeBaseInfo, KnowledgeDocumentInfo } from './types'
import { http } from './http'

/** 列出当前用户的知识库（带文档数/chunk 数） */
export async function listKnowledgeBases(): Promise<KnowledgeBaseInfo[]> {
  const { data } = await http.get<KnowledgeBaseInfo[]>('/knowledge-bases')
  return data
}

/** 创建知识库；同名返回 409 */
export async function createKnowledgeBase(name: string, description: string): Promise<KnowledgeBaseInfo> {
  const { data } = await http.post<KnowledgeBaseInfo>('/knowledge-bases', { name, description })
  return data
}

/** 更新名称/描述；PATCH 语义，只传需要改的字段 */
export async function updateKnowledgeBase(
  id: string,
  patch: { name?: string; description?: string },
): Promise<KnowledgeBaseInfo> {
  const { data } = await http.patch<KnowledgeBaseInfo>(`/knowledge-bases/${id}`, patch)
  return data
}

/** 删除知识库（PG 元数据 + 尽力清理 Milvus collection） */
export async function deleteKnowledgeBase(id: string): Promise<void> {
  await http.delete(`/knowledge-bases/${id}`)
}

/** 清空知识库内容（删任务、重置计数、drop collection、删上传产物） */
export async function clearKnowledgeBaseContent(id: string): Promise<void> {
  await http.post(`/knowledge-bases/${id}/clear`)
}

/** 上传文件并创建摄入任务（multipart 字段名 files） */
export async function uploadKnowledgeDocuments(id: string, files: File[]): Promise<IngestionTaskInfo> {
  const form = new FormData()
  files.forEach((file) => form.append('files', file))
  const { data } = await http.post<IngestionTaskInfo>(`/knowledge-bases/${id}/documents`, form)
  return data
}

/** 列出已成功入库的文档名与分块数 */
export async function listKnowledgeDocuments(id: string): Promise<KnowledgeDocumentInfo[]> {
  const { data } = await http.get<KnowledgeDocumentInfo[]>(`/knowledge-bases/${id}/documents`)
  return data
}

/** 列出知识库最近的摄入任务 */
export async function listIngestionTasks(id: string, limit = 20): Promise<IngestionTaskInfo[]> {
  const { data } = await http.get<IngestionTaskInfo[]>(`/knowledge-bases/${id}/tasks`, {
    params: { limit },
  })
  return data
}

/** 查询单个摄入任务（前端轮询） */
export async function getIngestionTask(id: string, taskId: string): Promise<IngestionTaskInfo> {
  const { data } = await http.get<IngestionTaskInfo>(`/knowledge-bases/${id}/tasks/${taskId}`)
  return data
}

/** 取消 queued/running 任务 */
export async function cancelIngestionTask(id: string, taskId: string): Promise<IngestionTaskInfo> {
  const { data } = await http.post<IngestionTaskInfo>(
    `/knowledge-bases/${id}/tasks/${taskId}/cancel`,
  )
  return data
}

/** 重试 failed/partial/cancelled 任务 */
export async function retryIngestionTask(id: string, taskId: string): Promise<IngestionTaskInfo> {
  const { data } = await http.post<IngestionTaskInfo>(
    `/knowledge-bases/${id}/tasks/${taskId}/retry`,
  )
  return data
}
