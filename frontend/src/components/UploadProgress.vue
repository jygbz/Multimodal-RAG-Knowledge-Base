<script setup>
import { ref, computed, watch, onUnmounted } from 'vue'
import {
  UploadFilled,
  Document,
  Scissor,
  Coin,
  Check,
  Close,
  Loading,
} from '@element-plus/icons-vue'

const props = defineProps({
  visible: { type: Boolean, default: false },
  // 0-100
  progress: { type: Number, default: 0 },
  // saving / parsing / chunking / indexing / done / error
  stage: { type: String, default: 'saving' },
  message: { type: String, default: '' },
  filename: { type: String, default: '' },
  error: { type: String, default: '' },
})

const emit = defineEmits(['close'])

// 阶段定义（顺序即流水线顺序）
const stages = [
  { key: 'saving', label: '保存文件', icon: UploadFilled },
  { key: 'parsing', label: '解析文档', icon: Document },
  { key: 'chunking', label: '智能分块', icon: Scissor },
  { key: 'indexing', label: '向量化入库', icon: Coin },
]

const isError = computed(() => props.stage === 'error')
const isDone = computed(() => props.stage === 'done')

// 计算每个阶段的状态：pending / active / done
const stageOrder = ['saving', 'parsing', 'chunking', 'indexing', 'done']
function stageStatus(key) {
  if (isError.value) {
    // 出错时，当前已进入的阶段标记为 done，未到的标记 pending
    return stageOrder.indexOf(key) < stageOrder.indexOf(props.stage) ? 'done' : 'pending'
  }
  const cur = stageOrder.indexOf(props.stage)
  const idx = stageOrder.indexOf(key)
  if (idx < cur || isDone.value) return 'done'
  if (idx === cur) return 'active'
  return 'pending'
}

// ---------- 环形进度参数 ----------
const radius = 70
const circumference = 2 * Math.PI * radius
const dashOffset = computed(() => {
  const p = Math.min(Math.max(props.progress, 0), 100)
  return circumference * (1 - p / 100)
})

// 环形渐变色根据进度变化
const ringColor = computed(() => {
  if (isError.value) return '#f56c6c'
  if (isDone.value) return '#67c23a'
  if (props.progress < 40) return '#409eff'
  if (props.progress < 75) return '#722ed1'
  return '#13c2c2'
})

// ---------- 计时器 ----------
const elapsed = ref(0)
let timer = null

watch(
  () => props.visible,
  (val) => {
    if (val) {
      elapsed.value = 0
      timer = setInterval(() => {
        elapsed.value += 1
      }, 1000)
    } else {
      if (timer) {
        clearInterval(timer)
        timer = null
      }
    }
  },
)

onUnmounted(() => {
  if (timer) clearInterval(timer)
})

function formatTime(s) {
  const m = Math.floor(s / 60)
  const sec = s % 60
  return `${String(m).padStart(2, '0')}:${String(sec).padStart(2, '0')}`
}

function handleClose() {
  emit('close')
}
</script>

<template>
  <transition name="progress-fade">
    <div v-if="visible" class="progress-overlay">
      <div class="progress-card">
        <!-- 关闭按钮（仅完成/出错时显示） -->
        <el-icon
          v-if="isDone || isError"
          class="close-btn"
          @click="handleClose"
        >
          <Close />
        </el-icon>

        <!-- 文件名 -->
        <div class="filename-row">
          <el-icon class="file-icon"><Document /></el-icon>
          <span class="filename" :title="filename">{{ filename }}</span>
        </div>

        <!-- 环形进度 -->
        <div class="ring-wrapper">
          <svg class="ring-svg" width="180" height="180" viewBox="0 0 180 180">
            <!-- 背景轨道 -->
            <circle
              cx="90" cy="90" :r="radius"
              fill="none"
              stroke="#eef0f5"
              stroke-width="10"
            />
            <!-- 进度环 -->
            <circle
              cx="90" cy="90" :r="radius"
              fill="none"
              :stroke="ringColor"
              stroke-width="10"
              stroke-linecap="round"
              :stroke-dasharray="circumference"
              :stroke-dashoffset="dashOffset"
              class="ring-progress"
              :class="{ 'ring-error': isError, 'ring-done': isDone }"
              transform="rotate(-90 90 90)"
            />
          </svg>
          <div class="ring-center">
            <template v-if="isError">
              <el-icon class="status-icon error-icon"><Close /></el-icon>
            </template>
            <template v-else-if="isDone">
              <el-icon class="status-icon done-icon"><Check /></el-icon>
            </template>
            <template v-else>
              <span class="percent">{{ progress }}</span>
              <span class="percent-sign">%</span>
            </template>
          </div>
        </div>

        <!-- 状态文案 -->
        <div class="status-text">
          <template v-if="isError">
            <span class="text-error">{{ error || message }}</span>
          </template>
          <template v-else-if="isDone">
            <span class="text-done">{{ message }}</span>
          </template>
          <template v-else>
            <el-icon class="loading-spin"><Loading /></el-icon>
            <span>{{ message }}</span>
          </template>
        </div>

        <!-- 阶段清单 -->
        <div class="stage-list">
          <div
            v-for="s in stages"
            :key="s.key"
            class="stage-item"
            :class="stageStatus(s.key)"
          >
            <div class="stage-icon-wrap">
              <el-icon v-if="stageStatus(s.key) === 'done'" class="stage-icon">
                <Check />
              </el-icon>
              <el-icon v-else-if="stageStatus(s.key) === 'active'" class="stage-icon spin">
                <Loading />
              </el-icon>
              <el-icon v-else class="stage-icon"><component :is="s.icon" /></el-icon>
            </div>
            <span class="stage-label">{{ s.label }}</span>
          </div>
        </div>

        <!-- 计时器 -->
        <div class="timer-row">
          <span class="timer-label">已用时</span>
          <span class="timer-value">{{ formatTime(elapsed) }}</span>
        </div>
      </div>
    </div>
  </transition>
</template>

<style scoped>
.progress-overlay {
  position: fixed;
  inset: 0;
  background: rgba(0, 0, 0, 0.45);
  backdrop-filter: blur(4px);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 3000;
}

.progress-card {
  position: relative;
  width: 420px;
  background: #fff;
  border-radius: 16px;
  padding: 32px 32px 24px;
  box-shadow: 0 20px 60px rgba(0, 0, 0, 0.25);
  display: flex;
  flex-direction: column;
  align-items: center;
}

.close-btn {
  position: absolute;
  top: 16px;
  right: 16px;
  font-size: 18px;
  color: #999;
  cursor: pointer;
  transition: color 0.2s;
}
.close-btn:hover {
  color: #333;
}

/* 文件名 */
.filename-row {
  display: flex;
  align-items: center;
  gap: 6px;
  max-width: 100%;
  margin-bottom: 20px;
}
.file-icon {
  color: #409eff;
  font-size: 16px;
  flex-shrink: 0;
}
.filename {
  font-size: 14px;
  color: #606266;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  max-width: 320px;
}

/* 环形进度 */
.ring-wrapper {
  position: relative;
  width: 180px;
  height: 180px;
  margin-bottom: 20px;
}
.ring-svg {
  display: block;
}
.ring-progress {
  transition: stroke-dashoffset 0.6s cubic-bezier(0.4, 0, 0.2, 1),
              stroke 0.4s ease;
}
.ring-error {
  animation: ring-shake 0.4s ease;
}
.ring-done {
  animation: ring-pop 0.5s ease;
}
@keyframes ring-shake {
  0%, 100% { transform: rotate(-90 90 90) translateX(0); }
  25% { transform: rotate(-90 90 90) translateX(-3px); }
  75% { transform: rotate(-90 90 90) translateX(3px); }
}
@keyframes ring-pop {
  0% { transform: rotate(-90 90 90) scale(1); }
  50% { transform: rotate(-90 90 90) scale(1.06); }
  100% { transform: rotate(-90 90 90) scale(1); }
}

.ring-center {
  position: absolute;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
}
.percent {
  font-size: 42px;
  font-weight: 700;
  color: #1f1f1f;
  font-variant-numeric: tabular-nums;
}
.percent-sign {
  font-size: 18px;
  font-weight: 600;
  color: #909399;
  margin-top: 8px;
}
.status-icon {
  font-size: 52px;
}
.done-icon {
  color: #67c23a;
}
.error-icon {
  color: #f56c6c;
}

/* 状态文案 */
.status-text {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 14px;
  color: #606266;
  margin-bottom: 24px;
  min-height: 22px;
  text-align: center;
}
.loading-spin {
  animation: spin 1s linear infinite;
  color: #409eff;
}
@keyframes spin {
  to { transform: rotate(360deg); }
}
.text-error {
  color: #f56c6c;
  font-weight: 500;
}
.text-done {
  color: #67c23a;
  font-weight: 500;
}

/* 阶段清单 */
.stage-list {
  display: flex;
  justify-content: space-between;
  width: 100%;
  margin-bottom: 20px;
  gap: 8px;
}
.stage-item {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 6px;
  flex: 1;
  opacity: 0.45;
  transition: opacity 0.3s ease;
}
.stage-item.active {
  opacity: 1;
}
.stage-item.done {
  opacity: 0.75;
}

.stage-icon-wrap {
  width: 36px;
  height: 36px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  background: #f0f2f5;
  transition: all 0.3s ease;
}
.stage-icon {
  font-size: 18px;
  color: #909399;
}
.stage-item.active .stage-icon-wrap {
  background: #ecf5ff;
}
.stage-item.active .stage-icon {
  color: #409eff;
}
.stage-item.done .stage-icon-wrap {
  background: #f0f9eb;
}
.stage-item.done .stage-icon {
  color: #67c23a;
}
.stage-item.active .spin {
  animation: spin 1s linear infinite;
}

.stage-label {
  font-size: 12px;
  color: #606266;
  white-space: nowrap;
}
.stage-item.active .stage-label {
  color: #409eff;
  font-weight: 600;
}
.stage-item.done .stage-label {
  color: #67c23a;
}

/* 计时器 */
.timer-row {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
}
.timer-label {
  color: #909399;
}
.timer-value {
  color: #606266;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}

/* 过渡动画 */
.progress-fade-enter-active,
.progress-fade-leave-active {
  transition: opacity 0.3s ease;
}
.progress-fade-enter-active .progress-card,
.progress-fade-leave-active .progress-card {
  transition: transform 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}
.progress-fade-enter-from,
.progress-fade-leave-to {
  opacity: 0;
}
.progress-fade-enter-from .progress-card,
.progress-fade-leave-to .progress-card {
  transform: scale(0.9) translateY(20px);
}
</style>
