/* ============================================================
   axios/fetch 请求层：session cookie + CSRF，统一错误处理
   - 浏览器没有任何 token；session ID 由后端写 HttpOnly cookie
   - 写请求自动带 X-CSRF-Token（值来自登录/会话响应，存内存）
   - 401 只表示会话失效，直接交给 authExpiredHandler 跳登录，不再刷新
   - 所有网络请求收敛到此实例或 fetchWithSession，组件内禁止直接 fetch
   ============================================================ */

import axios, { type AxiosError } from 'axios'

/** 后端 API 基础地址（Vite 从 .env 注入，兜底 localhost:8000） */
export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000'

/** 与后端 AUTH_CSRF_HEADER_NAME 对齐；改后端配置时同步改 VITE_CSRF_HEADER_NAME */
const CSRF_HEADER_NAME = import.meta.env.VITE_CSRF_HEADER_NAME ?? 'X-CSRF-Token'

/** CSRF 同步令牌只放内存；页面刷新后由 /auth/session 重新取 */
let csrfToken: string | null = null
/** 会话失效（401）时的回调，通常是跳登录页 */
let authExpiredHandler: (() => void) | null = null

export function setCsrfToken(token: string | null): void {
  csrfToken = token
}

export function setAuthExpiredHandler(handler: () => void): void {
  authExpiredHandler = handler
}

function isMutating(method?: string): boolean {
  return !['get', 'head', 'options'].includes((method ?? 'get').toLowerCase())
}

/** SSE 等 fetch 请求：自动带 cookie 与 CSRF，401 交给登录失效回调 */
export async function fetchWithSession(
  input: RequestInfo | URL,
  init: RequestInit = {},
): Promise<Response> {
  const headers = new Headers(init.headers)
  if (csrfToken && isMutating(init.method)) {
    headers.set(CSRF_HEADER_NAME, csrfToken)
  }

  const resp = await fetch(input, {
    ...init,
    headers,
    // 同源时默认就带 cookie；显式 include 兼容前后端分端口/分域部署
    credentials: init.credentials ?? 'include',
  })
  if (resp.status === 401) authExpiredHandler?.()
  return resp
}

/** 共享 axios 实例：自动带 cookie/CSRF，错误统一转成中文 Error */
export const http = axios.create({
  baseURL: API_BASE_URL,
  timeout: 300000, // 教材解析/问答为长任务，超时放宽
  withCredentials: true,
})

http.interceptors.request.use((config) => {
  if (csrfToken && isMutating(config.method)) {
    config.headers.set(CSRF_HEADER_NAME, csrfToken)
  }
  return config
})

http.interceptors.response.use(
  (res) => res,
  (err: AxiosError<{ detail?: string }>) => {
    const status = err.response?.status
    if (status === 401) authExpiredHandler?.()

    const detail = err.response?.data?.detail
    const msg = typeof detail === 'string' ? detail : `请求失败：HTTP ${status ?? '未知'}`
    return Promise.reject(new Error(msg))
  },
)
