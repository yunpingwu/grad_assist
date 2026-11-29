<script setup lang="ts">
/**
 * 登录 / 注册页
 * - 登录成功后端写 HttpOnly session cookie，auth store 只保留用户与 CSRF 令牌
 * - 支持 ?redirect=/path 登录后回到原页面；只接受站内绝对路径，避免开放重定向
 */
import { ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useAuthStore } from '../stores/auth'

const auth = useAuthStore()
const route = useRoute()
const router = useRouter()

const mode = ref<'login' | 'register'>('login')
const email = ref('')
const password = ref('')
const confirm = ref('')
const nickname = ref('')
const submitting = ref(false)
const error = ref('')

function toggleMode(): void {
  mode.value = mode.value === 'login' ? 'register' : 'login'
  password.value = ''
  confirm.value = ''
  error.value = ''
}

function redirectTarget(): string {
  const redirect = route.query.redirect
  return typeof redirect === 'string' && redirect.startsWith('/') && !redirect.startsWith('//')
    ? redirect
    : '/'
}

async function submit(): Promise<void> {
  error.value = ''
  const account = email.value.trim()
  if (!account || !password.value) {
    error.value = '请输入邮箱和密码'
    return
  }
  if (mode.value === 'register') {
    if (password.value.length < 8) {
      error.value = '密码至少 8 位'
      return
    }
    if (password.value !== confirm.value) {
      error.value = '两次输入的密码不一致'
      return
    }
  }

  submitting.value = true
  try {
    if (mode.value === 'login') {
      await auth.login(account, password.value)
    } else {
      await auth.register(account, password.value, nickname.value.trim() || undefined)
    }
    await router.replace(redirectTarget())
  } catch (err) {
    error.value = err instanceof Error ? err.message : '请求失败，请稍后重试'
  } finally {
    submitting.value = false
  }
}
</script>

<template>
  <main class="auth-page">
    <section class="auth-card">
      <div class="auth-brand">
        <span class="auth-glyph" aria-hidden="true">G</span>
        <div>
          <h1>{{ mode === 'login' ? '登录 GradAssist' : '注册 GradAssist' }}</h1>
          <p class="auth-sub">
            {{ mode === 'login' ? '继续你的教材问答与学习资料整理' : '创建账号，教材与对话历史随账号保存' }}
          </p>
        </div>
      </div>

      <form class="auth-form" @submit.prevent="submit">
        <label class="field">
          <span>邮箱</span>
          <input
            v-model="email"
            type="email"
            autocomplete="email"
            placeholder="you@example.com"
            required
          />
        </label>

        <label v-if="mode === 'register'" class="field">
          <span>昵称（可选）</span>
          <input
            v-model="nickname"
            type="text"
            autocomplete="nickname"
            maxlength="64"
            placeholder="怎么称呼你"
          />
        </label>

        <label class="field">
          <span>密码</span>
          <input
            v-model="password"
            type="password"
            :autocomplete="mode === 'login' ? 'current-password' : 'new-password'"
            :placeholder="mode === 'register' ? '至少 8 位' : '输入密码'"
            required
          />
        </label>

        <label v-if="mode === 'register'" class="field">
          <span>确认密码</span>
          <input
            v-model="confirm"
            type="password"
            autocomplete="new-password"
            placeholder="再输入一次"
            required
          />
        </label>

        <p v-if="error" class="auth-error">{{ error }}</p>

        <button class="submit-btn" type="submit" :disabled="submitting">
          {{ submitting ? '请稍候…' : mode === 'login' ? '登录' : '注册并登录' }}
        </button>
      </form>

      <p class="auth-switch">
        {{ mode === 'login' ? '还没有账号？' : '已有账号？' }}
        <button type="button" @click="toggleMode">{{ mode === 'login' ? '注册' : '去登录' }}</button>
      </p>
    </section>
  </main>
</template>

<style scoped>
.auth-page {
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: clamp(32px, 8vh, 96px) 20px;
}

.auth-card {
  width: min(440px, 92vw);
  padding: 32px;
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  box-shadow: 0 18px 50px rgba(33, 29, 22, 0.08);
}

.auth-brand {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin-bottom: 26px;
}

.auth-glyph {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 38px;
  height: 38px;
  flex: 0 0 38px;
  background: var(--accent);
  color: var(--surface);
  font-family: var(--font-display);
  font-weight: 900;
  font-size: 21px;
  transform: rotate(-4deg);
}

.auth-brand h1 {
  font-family: var(--font-display);
  font-size: 23px;
  font-weight: 900;
  letter-spacing: 0.02em;
}

.auth-sub {
  margin-top: 6px;
  color: var(--ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.auth-form {
  display: grid;
  gap: 16px;
}

.field {
  display: grid;
  gap: 6px;
}

.field span {
  font-family: var(--font-mono);
  font-size: 13px;
  letter-spacing: 0.08em;
  color: var(--ink-2);
}

.field input {
  width: 100%;
  padding: 10px 12px;
  border: 1px solid var(--line);
  border-radius: var(--radius);
  background: var(--paper);
  color: var(--ink);
  font-family: var(--font-body);
  font-size: 15px;
  outline: none;
  transition: border-color 0.2s var(--ease-out), background 0.2s var(--ease-out);
}

.field input:focus {
  border-color: var(--accent);
  background: var(--surface);
}

.auth-error {
  padding: 9px 12px;
  border: 1px solid rgba(163, 39, 31, 0.28);
  border-radius: var(--radius);
  background: var(--bad-soft);
  color: var(--bad);
  font-size: 14px;
  line-height: 1.5;
}

.submit-btn {
  margin-top: 4px;
  padding: 11px 16px;
  border: none;
  border-radius: var(--radius);
  background: var(--accent);
  color: #fff;
  font-family: var(--font-mono);
  font-size: 14px;
  letter-spacing: 0.08em;
  transition: background 0.2s var(--ease-out), transform 0.2s var(--ease-out);
}

.submit-btn:hover:not(:disabled) {
  background: var(--accent-deep);
  transform: translateY(-1px);
}

.submit-btn:disabled {
  opacity: 0.6;
  cursor: not-allowed;
}

.auth-switch {
  margin-top: 20px;
  text-align: center;
  color: var(--ink-2);
  font-size: 14px;
}

.auth-switch button {
  border: none;
  background: transparent;
  color: var(--accent);
  font-size: 14px;
  padding: 0 2px;
}

.auth-switch button:hover {
  color: var(--accent-deep);
  text-decoration: underline;
}
</style>
