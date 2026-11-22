import { createApp } from 'vue'
import { createPinia } from 'pinia'
import App from './App.vue'
import router from './router'
import { setAuthExpiredHandler } from './api/http'
import 'katex/dist/katex.min.css'
import './styles/main.css'

const app = createApp(App)
const pinia = createPinia()

app.use(pinia)
// session 失效（401）时统一回登录页；先注册再安装 router，避免首个导航期间的 401 漏掉
setAuthExpiredHandler(() => {
  void router.push({ name: 'login' })
})
app.use(router)

app.mount('#app')
