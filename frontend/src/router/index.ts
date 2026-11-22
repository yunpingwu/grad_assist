import { createRouter, createWebHistory } from 'vue-router'
import LibraryView from '../views/LibraryView.vue'
import LoginView from '../views/LoginView.vue'
import HomeView from '../views/HomeView.vue'
import ProgressView from '../views/ProgressView.vue'
import ChatView from '../views/ChatView.vue'
import { useAuthStore } from '../stores/auth'

/**
 * 路由配置：
 * /login    登录 / 注册（公开）
 * /         书架（教材列表，点击进入对话）
 * /ingest   添加教材（上传 → 解析，原首页逻辑）
 * /progress 摄入进度（task_id 经 query 传递）
 * /chat     多轮对话（textbook 经 query 传递）
 *
 * 除 /login 外统一走登录守卫；浏览器只有 HttpOnly session cookie，刷新页面时
 * 由 auth store 调 /auth/session 恢复用户与 CSRF 令牌。
 */
const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  routes: [
    { path: '/login', name: 'login', component: LoginView },
    { path: '/', name: 'library', component: LibraryView },
    { path: '/ingest', name: 'ingest', component: HomeView },
    { path: '/progress', name: 'progress', component: ProgressView },
    { path: '/chat', name: 'chat', component: ChatView },
  ],
})

router.beforeEach(async (to) => {
  const auth = useAuthStore()
  await auth.ensureInitialized()

  if (to.name === 'login') {
    return auth.isAuthenticated ? { name: 'library' } : true
  }
  if (!auth.isAuthenticated) {
    return { name: 'login', query: { redirect: to.fullPath } }
  }
  return true
})

export default router
