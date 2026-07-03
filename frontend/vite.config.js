import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// Vite 配置：开发服务器通过 proxy 将 /api 请求转发到后端 FastAPI（默认 http://localhost:8000）
export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        // SSE 流式响应需要禁用缓冲，确保进度事件实时到达前端
        configure: (proxy) => {
          proxy.on('proxyRes', (proxyRes) => {
            // 对 SSE 响应禁用压缩与缓冲
            if (proxyRes.headers['content-type']?.includes('text/event-stream')) {
              proxyRes.headers['cache-control'] = 'no-cache'
              proxyRes.headers['x-accel-buffering'] = 'no'
            }
          })
        },
      },
    },
  },
})
