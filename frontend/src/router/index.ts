import { createRouter, createWebHistory } from 'vue-router'
import KnowledgeView from '../views/KnowledgeView.vue'
import KnowledgeDetailView from '../views/KnowledgeDetailView.vue'
import LoginView from '../views/LoginView.vue'
import ChatView from '../views/ChatView.vue'
import { useAuthStore } from '../stores/auth'

/**
 * 路由配置：
 * /login             登录 / 注册（公开）
 * /                  重定向到知识库
 * /knowledge         知识库首页（默认落地页）
 * /knowledge/:id     知识库详情（资料列表）
 * /chat              多轮对话（旧教材链路，检索切换到 KB 后再改）
 *
 * 除 /login 外统一走登录守卫；浏览器只有 HttpOnly session cookie，刷新页面时
 * 由 auth store 调 /auth/session 恢复用户与 CSRF 令牌。
 */
const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  routes: [
    { path: '/login', name: 'login', component: LoginView },
    { path: '/', redirect: { name: 'knowledge' } },
    { path: '/knowledge', name: 'knowledge', component: KnowledgeView },
    { path: '/knowledge/:id', name: 'knowledge-detail', component: KnowledgeDetailView },
    { path: '/chat', name: 'chat', component: ChatView },
  ],
})

router.beforeEach(async (to) => {
  const auth = useAuthStore()
  await auth.ensureInitialized()

  if (to.name === 'login') {
    return auth.isAuthenticated ? { name: 'knowledge' } : true
  }
  if (!auth.isAuthenticated) {
    return { name: 'login', query: { redirect: to.fullPath } }
  }
  return true
})

export default router
