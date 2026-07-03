import { createRouter, createWebHistory } from 'vue-router'
import FilesView from '../views/FilesView.vue'
import ChatView from '../views/ChatView.vue'

// 路由配置：/files 知识库管理、/chat 对话窗口
const routes = [
  {
    path: '/',
    redirect: '/files',
  },
  {
    path: '/files',
    name: 'files',
    component: FilesView,
    meta: { title: '知识库管理' },
  },
  {
    path: '/chat',
    name: 'chat',
    component: ChatView,
    meta: { title: '对话窗口' },
  },
]

const router = createRouter({
  history: createWebHistory(),
  routes,
})

export default router
