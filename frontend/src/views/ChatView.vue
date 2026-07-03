<script setup>
import { ref, nextTick, onMounted } from 'vue'
import { ElMessage } from 'element-plus'
import { Promotion, Picture, Close, Loading } from '@element-plus/icons-vue'
import { askQuestion, askWithImage } from '../api'
import CitationList from '../components/CitationList.vue'

// 对话消息列表：{ role: 'user'|'assistant', content, citations, image, loading }
const messages = ref([])
// 输入框文本
const inputText = ref('')
// 整体发送中状态
const sending = ref(false)
// 待发送的图片文件
const pendingImage = ref(null)
// 图片预览 URL
const imageUrl = ref('')
// 消息列表滚动容器引用
const scrollRef = ref(null)

// 图片选择处理
function handleImageChange(file) {
  // file 为 el-upload 的文件对象
  pendingImage.value = file.raw
  imageUrl.value = URL.createObjectURL(file.raw)
}

// 移除已选图片
function removeImage() {
  pendingImage.value = null
  if (imageUrl.value) {
    URL.revokeObjectURL(imageUrl.value)
    imageUrl.value = ''
  }
}

// 发送消息
async function handleSend() {
  const question = inputText.value.trim()
  if (!question && !pendingImage.value) {
    ElMessage.warning('请输入问题或上传图片')
    return
  }
  if (sending.value) return

  // 构造用户消息
  const userMsg = {
    role: 'user',
    content: question,
    image: imageUrl.value || null,
  }
  messages.value.push(userMsg)

  // 构造 AI 占位消息（loading 态）
  const aiMsg = {
    role: 'assistant',
    content: '',
    citations: [],
    loading: true,
  }
  messages.value.push(aiMsg)

  // 清空输入
  inputText.value = ''
  const imageFile = pendingImage.value
  removeImage()
  sending.value = true

  await scrollToBottom()

  try {
    let res
    if (imageFile) {
      // 图文问答
      res = await askWithImage(question || '请根据图片内容回答', imageFile)
    } else {
      // 文本问答
      res = await askQuestion(question)
    }
    // 更新 AI 消息
    const idx = messages.value.indexOf(aiMsg)
    if (idx !== -1) {
      messages.value[idx] = {
        role: 'assistant',
        content: res.answer || '（无回答）',
        citations: res.citations || [],
        loading: false,
      }
    }
  } catch (e) {
    // 错误已由拦截器统一提示，更新占位消息
    const idx = messages.value.indexOf(aiMsg)
    if (idx !== -1) {
      messages.value[idx] = {
        role: 'assistant',
        content: '回答失败，请重试',
        citations: [],
        loading: false,
        error: true,
      }
    }
  } finally {
    sending.value = false
    await scrollToBottom()
  }
}

// 滚动到底部
async function scrollToBottom() {
  await nextTick()
  if (scrollRef.value) {
    scrollRef.value.scrollTop = scrollRef.value.scrollHeight
  }
}

// 回车发送（Shift+Enter 换行）
function handleKeydown(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault()
    handleSend()
  }
}

onMounted(() => {
  scrollToBottom()
})
</script>

<template>
  <div class="chat-view">
    <!-- 对话消息列表 -->
    <div ref="scrollRef" class="message-list">
      <div v-if="!messages.length" class="empty-state">
        <el-icon :size="40" color="#c0c4cc"><Promotion /></el-icon>
        <p>开始与知识库对话吧</p>
        <p class="hint">支持文本提问，也可上传图片进行图文问答</p>
      </div>

      <div
        v-for="(msg, idx) in messages"
        :key="idx"
        class="message-row"
        :class="msg.role"
      >
        <div class="avatar">
          {{ msg.role === 'user' ? '我' : 'AI' }}
        </div>
        <div class="bubble">
          <!-- 用户图片 -->
          <div v-if="msg.role === 'user' && msg.image" class="msg-image">
            <el-image :src="msg.image" fit="contain" style="max-width: 200px; max-height: 200px;" />
          </div>
          <!-- 文本内容 -->
          <div v-if="msg.role === 'user'" class="msg-text">{{ msg.content }}</div>

          <!-- AI 回答 -->
          <template v-if="msg.role === 'assistant'">
            <div v-if="msg.loading" class="loading-block">
              <el-icon class="is-loading"><Loading /></el-icon>
              <span>正在思考中...</span>
            </div>
            <template v-else>
              <div class="msg-text" :class="{ error: msg.error }">{{ msg.content }}</div>
              <!-- 引用列表 -->
              <div v-if="msg.citations && msg.citations.length" class="citations-block">
                <div class="citations-title">引用来源：</div>
                <CitationList :citations="msg.citations" />
              </div>
            </template>
          </template>
        </div>
      </div>
    </div>

    <!-- 输入区 -->
    <div class="input-area">
      <!-- 图片预览 -->
      <div v-if="imageUrl" class="image-preview">
        <el-image :src="imageUrl" fit="contain" class="preview-img" />
        <el-button
          circle
          size="small"
          :icon="Close"
          class="remove-btn"
          @click="removeImage"
        />
      </div>

      <div class="input-row">
        <!-- 图片上传按钮 -->
        <el-upload
          :show-file-list="false"
          :auto-upload="false"
          accept="image/*"
          :on-change="handleImageChange"
        >
          <el-button :icon="Picture" circle title="上传图片" />
        </el-upload>

        <!-- 文本输入 -->
        <el-input
          v-model="inputText"
          type="textarea"
          :autosize="{ minRows: 1, maxRows: 4 }"
          placeholder="输入问题，Enter 发送，Shift+Enter 换行"
          resize="none"
          @keydown="handleKeydown"
        />

        <!-- 发送按钮 -->
        <el-button
          type="primary"
          :icon="Promotion"
          :loading="sending"
          @click="handleSend"
        >
          发送
        </el-button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.chat-view {
  display: flex;
  flex-direction: column;
  height: 100%;
  background: #fff;
  border-radius: 8px;
  overflow: hidden;
}

/* 消息列表 */
.message-list {
  flex: 1;
  overflow-y: auto;
  padding: 20px;
  background: #f5f7fa;
}

.empty-state {
  height: 100%;
  display: flex;
  flex-direction: column;
  justify-content: center;
  align-items: center;
  color: #909399;
}

.empty-state p {
  margin: 8px 0 0 0;
}

.empty-state .hint {
  font-size: 13px;
  color: #c0c4cc;
}

/* 单条消息 */
.message-row {
  display: flex;
  margin-bottom: 20px;
  align-items: flex-start;
}

.message-row.user {
  flex-direction: row-reverse;
}

.avatar {
  width: 36px;
  height: 36px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 13px;
  font-weight: 600;
  color: #fff;
  flex-shrink: 0;
}

.message-row.user .avatar {
  background: #1890ff;
  margin-left: 12px;
}

.message-row.assistant .avatar {
  background: #67c23a;
  margin-right: 12px;
}

.bubble {
  max-width: 70%;
  padding: 12px 16px;
  border-radius: 8px;
  font-size: 14px;
  line-height: 1.6;
  word-break: break-word;
}

.message-row.user .bubble {
  background: #1890ff;
  color: #fff;
}

.message-row.assistant .bubble {
  background: #fff;
  color: #1f1f1f;
  border: 1px solid #e8e8e8;
}

.msg-image {
  margin-bottom: 8px;
}

.msg-image :deep(.el-image) {
  border-radius: 4px;
  border: 1px solid rgba(255, 255, 255, 0.3);
}

.msg-text {
  white-space: pre-wrap;
}

.msg-text.error {
  color: #f56c6c;
}

/* 加载状态 */
.loading-block {
  display: flex;
  align-items: center;
  gap: 8px;
  color: #909399;
}

/* 引用区 */
.citations-block {
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px dashed #e8e8e8;
}

.citations-title {
  font-size: 13px;
  color: #8c8c8c;
  margin-bottom: 6px;
}

/* 输入区 */
.input-area {
  border-top: 1px solid #e8e8e8;
  padding: 12px 16px;
  background: #fff;
}

.image-preview {
  position: relative;
  display: inline-block;
  margin-bottom: 8px;
}

.preview-img {
  width: 80px;
  height: 80px;
  border-radius: 4px;
  border: 1px solid #e8e8e8;
}

.remove-btn {
  position: absolute;
  top: -8px;
  right: -8px;
}

.input-row {
  display: flex;
  align-items: flex-end;
  gap: 8px;
}

.input-row :deep(.el-textarea) {
  flex: 1;
}
</style>
