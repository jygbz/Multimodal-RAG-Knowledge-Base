import { createApp } from 'vue'
import ElementPlus from 'element-plus'
import 'element-plus/dist/index.css'
import App from './App.vue'
import router from './router'

// 应用入口：注册 Vue、ElementPlus、路由
const app = createApp(App)
app.use(ElementPlus)
app.use(router)
app.mount('#app')
