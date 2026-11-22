/* ============================================================
   认证 API：登录 / 注册 / 当前会话 / 登出
   - 浏览器认证只靠 HttpOnly session cookie，前端不接触任何 token
   - CSRF 令牌随登录/会话响应返回，存 Pinia 内存并由 http 层注入请求头
   - login/register/session 用 rawHttp，避免 401 触发全局跳登录递归
   ============================================================ */

import axios from 'axios'
import { API_BASE_URL, http } from './http'

export interface AuthUser {
  id: number
  email: string
  nickname: string | null
  created_at: string
}

export interface AuthResponse {
  user: AuthUser
  csrf_token: string
  expires_in: number
}

const rawHttp = axios.create({
  baseURL: API_BASE_URL,
  timeout: 15000,
  // 分端口/分域开发时也要收发 session cookie
  withCredentials: true,
})

/** 把 axios 错误转成可展示的中文 Error；rawHttp 没有共享拦截器，在这里统一提取 detail */
export function toAuthError(err: unknown): Error {
  if (axios.isAxiosError(err)) {
    const detail = err.response?.data?.detail
    if (typeof detail === 'string' && detail) return new Error(detail)
  }
  return new Error('请求失败，请稍后重试')
}

export async function login(email: string, password: string): Promise<AuthResponse> {
  const { data } = await rawHttp.post<AuthResponse>('/auth/login', { email, password })
  return data
}

export async function register(
  email: string,
  password: string,
  nickname?: string,
): Promise<AuthResponse> {
  const { data } = await rawHttp.post<AuthResponse>('/auth/register', {
    email,
    password,
    nickname: nickname || null,
  })
  return data
}

/** 页面刷新后恢复登录态：session cookie 仍在就返回用户与新的 CSRF 令牌 */
export async function session(): Promise<AuthResponse> {
  const { data } = await rawHttp.get<AuthResponse>('/auth/session')
  return data
}

/** 登出：共享 http 会自动带 CSRF 头 */
export async function logout(): Promise<void> {
  await http.post('/auth/logout')
}

/** 取当前用户；只依赖 session cookie */
export async function me(): Promise<AuthUser> {
  const { data } = await http.get<AuthUser>('/auth/me')
  return data
}
