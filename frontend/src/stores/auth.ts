/* ============================================================
   认证 store：浏览器只持有 HttpOnly session cookie
   - 前端不保存任何令牌，也不做 401 刷新
   - CSRF 令牌随登录/会话响应返回，存内存并交给 http 层注入
   - 页面刷新后调用 /auth/session 恢复用户与 CSRF 令牌
   ============================================================ */

import { computed, ref } from 'vue'
import { defineStore } from 'pinia'
import * as authApi from '../api/auth'
import type { AuthResponse, AuthUser } from '../api/auth'
import { setCsrfToken } from '../api/http'

export const useAuthStore = defineStore('auth', () => {
  const user = ref<AuthUser | null>(null)
  const initialized = ref(false)
  /** 并发守卫同时触发恢复时只跑一次 */
  let initPromise: Promise<void> | null = null

  const isAuthenticated = computed(() => Boolean(user.value))
  const displayName = computed(() => user.value?.nickname || user.value?.email || '')

  function applySession(data: AuthResponse): void {
    user.value = data.user
    setCsrfToken(data.csrf_token)
    initialized.value = true
  }

  function clear(): void {
    user.value = null
    setCsrfToken(null)
    initialized.value = true
  }

  async function login(email: string, password: string): Promise<void> {
    try {
      applySession(await authApi.login(email, password))
    } catch (err) {
      throw authApi.toAuthError(err)
    }
  }

  async function register(email: string, password: string, nickname?: string): Promise<void> {
    try {
      applySession(await authApi.register(email, password, nickname))
    } catch (err) {
      throw authApi.toAuthError(err)
    }
  }

  /** 页面首次加载：session cookie 仍在就恢复用户和 CSRF 令牌 */
  async function ensureInitialized(): Promise<void> {
    if (initialized.value) return
    if (!initPromise) {
      initPromise = (async () => {
        // 旧版本遗留的明文 refresh token：后端已不再接受，清掉避免 XSS 继续读到
        try {
          sessionStorage.removeItem('gradassist_refresh_token')
        } catch {
          // 隐私模式可能禁用 storage；旧值本就不可用，忽略
        }
        try {
          applySession(await authApi.session())
        } catch {
          clear()
        }
      })().finally(() => {
        initPromise = null
      })
    }
    await initPromise
  }

  /** 登出：UI 先退出，再尽力撤销服务端 session 并清 cookie */
  async function logout(): Promise<void> {
    if (!user.value) {
      clear()
      return
    }
    // 先只清 UI，保留 http 模块里的 CSRF 令牌给 logout 请求使用
    user.value = null
    try {
      await authApi.logout()
    } catch {
      // 本地已退出；网络/会话失效时无法做到服务端撤销，不阻塞 UI
    }
    clear()
  }

  return {
    user,
    initialized,
    isAuthenticated,
    displayName,
    login,
    register,
    ensureInitialized,
    logout,
    clear,
  }
})
