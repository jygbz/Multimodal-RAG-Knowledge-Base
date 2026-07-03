<script setup>
import { computed } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { Files, ChatDotRound } from '@element-plus/icons-vue'

const route = useRoute()
const router = useRouter()

// 当前激活的菜单项
const activeMenu = computed(() => route.path)

// 菜单项配置
const menuItems = [
  { index: '/files', title: '知识库管理', icon: Files },
  { index: '/chat', title: '对话窗口', icon: ChatDotRound },
]

function handleSelect(index) {
  router.push(index)
}
</script>

<template>
  <el-container class="app-container">
    <!-- 侧边栏导航 -->
    <el-aside width="220px" class="app-aside">
      <div class="app-logo">
        <span class="logo-text">多模态 RAG</span>
        <span class="logo-sub">知识库系统</span>
      </div>
      <el-menu
        :default-active="activeMenu"
        class="app-menu"
        @select="handleSelect"
      >
        <el-menu-item
          v-for="item in menuItems"
          :key="item.index"
          :index="item.index"
        >
          <el-icon><component :is="item.icon" /></el-icon>
          <span>{{ item.title }}</span>
        </el-menu-item>
      </el-menu>
    </el-aside>

    <!-- 主内容区 -->
    <el-container>
      <el-header class="app-header">
        <span class="header-title">{{ route.meta.title }}</span>
      </el-header>
      <el-main class="app-main">
        <router-view />
      </el-main>
    </el-container>
  </el-container>
</template>

<style scoped>
.app-container {
  height: 100vh;
}

.app-aside {
  background: #001529;
  display: flex;
  flex-direction: column;
}

.app-logo {
  height: 60px;
  display: flex;
  flex-direction: column;
  justify-content: center;
  align-items: center;
  color: #fff;
  border-bottom: 1px solid rgba(255, 255, 255, 0.08);
}

.logo-text {
  font-size: 18px;
  font-weight: 600;
  letter-spacing: 1px;
}

.logo-sub {
  font-size: 12px;
  color: rgba(255, 255, 255, 0.55);
  margin-top: 2px;
}

.app-menu {
  border-right: none;
  background: transparent;
}

/* 菜单项文字颜色（深色侧边栏） */
.app-menu :deep(.el-menu-item) {
  color: rgba(255, 255, 255, 0.75);
}

.app-menu :deep(.el-menu-item:hover) {
  background: rgba(255, 255, 255, 0.06);
  color: #fff;
}

.app-menu :deep(.el-menu-item.is-active) {
  background: #1890ff;
  color: #fff;
}

.app-header {
  background: #fff;
  border-bottom: 1px solid #e8e8e8;
  display: flex;
  align-items: center;
  padding: 0 24px;
}

.header-title {
  font-size: 16px;
  font-weight: 600;
  color: #1f1f1f;
}

.app-main {
  background: #f0f2f5;
  padding: 20px;
  overflow: auto;
}
</style>

<style>
/* 全局基础样式 */
html,
body,
#app {
  margin: 0;
  padding: 0;
  height: 100%;
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto,
    'Helvetica Neue', Arial, 'PingFang SC', 'Microsoft YaHei', sans-serif;
}
</style>
