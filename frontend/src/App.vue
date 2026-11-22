<script setup lang="ts">
/** 根组件：全局页眉（账号 / 登出）+ 路由出口 */

import { useRouter } from 'vue-router'
import { NConfigProvider, NDialogProvider, NMessageProvider } from 'naive-ui'
import { API_BASE_URL } from './api/http'
import { useAuthStore } from './stores/auth'
import { paperInkTheme } from './theme/naive'

const auth = useAuthStore()
const router = useRouter()

async function handleLogout(): Promise<void> {
  // store 内先让 UI 退出，再尽力撤销服务端 session
  await auth.logout()
  await router.push({ name: 'login' })
}
</script>

<template>
  <n-config-provider :theme-overrides="paperInkTheme">
    <n-message-provider>
      <n-dialog-provider>
        <div class="app">
          <header class="site-header">
            <router-link class="brand" to="/">
              <span class="brand-glyph" aria-hidden="true">G</span>
              <span class="brand-name">GradAssist</span>
              <span class="brand-sep">/</span>
              <span class="brand-sub">教材问答</span>
            </router-link>

            <nav class="header-actions">
              <template v-if="auth.isAuthenticated">
                <span class="user-chip" :title="auth.user?.email">{{ auth.displayName }}</span>
                <button class="logout-btn" type="button" @click="handleLogout">退出</button>
              </template>
              <router-link v-else class="login-link" to="/login">登录</router-link>

              <router-link class="add-btn" to="/ingest">＋ 添加教材</router-link>
              <a class="header-link" :href="`${API_BASE_URL}/docs`" target="_blank" rel="noopener">
                API 文档 <span aria-hidden="true">↗</span>
              </a>
            </nav>
          </header>

          <router-view />
        </div>
      </n-dialog-provider>
    </n-message-provider>
  </n-config-provider>
</template>

<style scoped>
.app {
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}

.site-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 20px clamp(20px, 5vw, 64px);
  border-bottom: 1px solid var(--line);
}

.brand {
  display: flex;
  align-items: baseline;
  gap: 10px;
}

.brand-glyph {
  align-self: center;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 30px;
  height: 30px;
  background: var(--accent);
  color: var(--surface);
  font-family: var(--font-display);
  font-weight: 900;
  font-size: 17px;
  transform: rotate(-4deg);
}

.brand-name {
  font-family: var(--font-display);
  font-weight: 900;
  font-size: 19px;
  letter-spacing: 0.02em;
}

.brand-sep {
  color: var(--ink-3);
}

.brand-sub {
  font-family: var(--font-mono);
  font-size: 12px;
  letter-spacing: 0.14em;
  color: var(--ink-2);
}

.header-actions {
  display: flex;
  align-items: center;
  gap: 10px;
}

.user-chip {
  max-width: 220px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  padding: 6px 11px;
  border: 1px solid var(--line);
  border-radius: var(--radius);
  background: var(--surface);
  color: var(--ink-2);
  font-family: var(--font-mono);
  font-size: 12px;
}

.logout-btn,
.login-link {
  font-family: var(--font-mono);
  font-size: 12px;
  letter-spacing: 0.08em;
  color: var(--ink-2);
  background: transparent;
  border: 1px solid var(--line);
  padding: 7px 14px;
  border-radius: var(--radius);
  transition: color 0.2s var(--ease-out), border-color 0.2s var(--ease-out), background 0.2s var(--ease-out);
}

.logout-btn:hover,
.login-link:hover {
  color: var(--accent);
  border-color: var(--accent);
  background: var(--accent-soft);
}

.add-btn {
  font-family: var(--font-mono);
  font-size: 12px;
  letter-spacing: 0.08em;
  color: #fff;
  background: var(--accent);
  padding: 7px 14px;
  border-radius: var(--radius);
  transition: background 0.2s var(--ease-out), transform 0.2s var(--ease-out);
}

.add-btn:hover {
  background: var(--accent-deep);
  transform: translateY(-1px);
}

.header-link {
  font-family: var(--font-mono);
  font-size: 12px;
  letter-spacing: 0.08em;
  color: var(--ink-2);
  padding: 6px 12px;
  border: 1px solid var(--line);
  border-radius: var(--radius);
  transition: color 0.2s var(--ease-out), border-color 0.2s var(--ease-out), background 0.2s var(--ease-out);
}

.header-link:hover {
  color: var(--accent);
  border-color: var(--accent);
  background: var(--accent-soft);
}

@media (max-width: 760px) {
  .site-header {
    flex-direction: column;
    align-items: flex-start;
    gap: 12px;
  }

  .header-actions {
    flex-wrap: wrap;
  }

  .user-chip {
    max-width: 150px;
  }
}
</style>
