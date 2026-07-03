<script setup>
import { ref, onMounted } from 'vue'
import { ElMessage } from 'element-plus'
import { UploadFilled, Delete } from '@element-plus/icons-vue'
import { uploadFileStream, uploadFile, listFiles, deleteFile } from '../api'
import UploadProgress from '../components/UploadProgress.vue'

// 知识库文件列表
const fileList = ref([])
// 列表加载状态
const loading = ref(false)
// 上传中状态（用于禁用重复上传）
const uploading = ref(false)

// ---------- 进度面板状态 ----------
const progressVisible = ref(false)
const progressData = ref({
  progress: 0,
  stage: 'saving',
  message: '',
  filename: '',
  error: '',
})

// 支持的文件类型
const acceptTypes = '.pdf,.doc,.docx,.png,.jpg,.jpeg,.bmp,.webp,.tiff'

// 自定义上传：优先使用 SSE 流式进度接口，失败时回退到普通上传
async function handleUpload(options) {
  const { file } = options
  uploading.value = true

  // 重置进度面板并展示
  progressData.value = {
    progress: 0,
    stage: 'saving',
    message: '准备上传...',
    filename: file.name,
    error: '',
  }
  progressVisible.value = true

  try {
    const res = await uploadFileStream(file, (data) => {
      progressData.value = {
        progress: data.progress ?? progressData.value.progress,
        stage: data.stage ?? progressData.value.stage,
        message: data.message ?? progressData.value.message,
        filename: data.filename || file.name,
        error: data.stage === 'error' ? (data.message || '') : '',
      }
    })
    ElMessage.success(`上传成功：${res.filename}，入库 ${res.chunk_count} 个分块`)
    await fetchFiles()
  } catch (e) {
    // SSE 接口不可用时回退到普通上传（无进度但保证可用）
    if (!progressData.value.error) {
      progressVisible.value = false
    }
    try {
      const res = await uploadFile(file)
      ElMessage.success(`上传成功：${res.filename}，入库 ${res.chunk_count} 个分块`)
      await fetchFiles()
    } catch (e2) {
      // 错误已由拦截器统一提示
    }
  } finally {
    uploading.value = false
    // 出错时保留面板供用户查看错误，点击关闭；成功时延迟关闭
    if (progressData.value.stage !== 'error') {
      setTimeout(() => {
        progressVisible.value = false
      }, 1200)
    }
  }
}

// 进度面板关闭
function handleProgressClose() {
  progressVisible.value = false
}

// 上传前校验
function beforeUpload(file) {
  // 限制单个文件大小 50MB
  const maxSize = 50 * 1024 * 1024
  if (file.size > maxSize) {
    ElMessage.error('文件大小不能超过 50MB')
    return false
  }
  return true
}

// 获取文件列表
async function fetchFiles() {
  loading.value = true
  try {
    const res = await listFiles()
    fileList.value = res.files || []
  } catch (e) {
    // 错误已由拦截器统一提示
  } finally {
    loading.value = false
  }
}

// 删除文件
async function handleDelete(file) {
  try {
    await deleteFile(file.file_id)
    ElMessage.success('删除成功')
    await fetchFiles()
  } catch (e) {
    // 错误已由拦截器统一提示
  }
}

// 格式化上传时间（ISO 字符串转为本地可读格式）
function formatTime(iso) {
  if (!iso) return '-'
  const d = new Date(iso)
  if (isNaN(d.getTime())) return iso
  const pad = (n) => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`
}

onMounted(() => {
  fetchFiles()
})
</script>

<template>
  <div class="files-view">
    <!-- 文件上传区 -->
    <el-card class="upload-card" shadow="never">
      <template #header>
        <span class="card-title">文件上传</span>
      </template>
      <el-upload
        class="upload-dragger"
        drag
        :show-file-list="false"
        :http-request="handleUpload"
        :before-upload="beforeUpload"
        :accept="acceptTypes"
        :disabled="uploading"
        multiple
      >
        <el-icon class="el-icon--upload"><UploadFilled /></el-icon>
        <div class="el-upload__text">
          将文件拖拽到此处，或<em>点击上传</em>
        </div>
        <template #tip>
          <div class="el-upload__tip">
            支持 PDF / Word / 图片（PNG、JPG 等），单个文件不超过 50MB
          </div>
        </template>
      </el-upload>
    </el-card>

    <!-- 知识库列表 -->
    <el-card class="list-card" shadow="never">
      <template #header>
        <div class="list-header">
          <span class="card-title">知识库列表</span>
          <el-button
            type="primary"
            link
            :loading="loading"
            @click="fetchFiles"
          >
            刷新
          </el-button>
        </div>
      </template>

      <el-table
        v-loading="loading"
        :data="fileList"
        stripe
        empty-text="暂无文件，请先上传"
        style="width: 100%"
      >
        <el-table-column type="index" label="#" width="60" align="center" />
        <el-table-column prop="filename" label="文件名" min-width="240" show-overflow-tooltip />
        <el-table-column prop="chunk_count" label="分块数量" width="120" align="center" />
        <el-table-column label="上传时间" width="200" align="center">
          <template #default="{ row }">
            {{ formatTime(row.upload_time) }}
          </template>
        </el-table-column>
        <el-table-column label="操作" width="120" align="center" fixed="right">
          <template #default="{ row }">
            <el-popconfirm
              title="确定删除该文件吗？删除后不可恢复"
              confirm-button-text="删除"
              cancel-button-text="取消"
              confirm-button-type="danger"
              @confirm="handleDelete(row)"
            >
              <template #reference>
                <el-button type="danger" link :icon="Delete">
                  删除
                </el-button>
              </template>
            </el-popconfirm>
          </template>
        </el-table-column>
      </el-table>
    </el-card>

    <!-- 高级进度面板 -->
    <UploadProgress
      :visible="progressVisible"
      :progress="progressData.progress"
      :stage="progressData.stage"
      :message="progressData.message"
      :filename="progressData.filename"
      :error="progressData.error"
      @close="handleProgressClose"
    />
  </div>
</template>

<style scoped>
.files-view {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.card-title {
  font-size: 15px;
  font-weight: 600;
  color: #1f1f1f;
}

.upload-card :deep(.el-card__body) {
  padding: 20px;
}

.upload-dragger {
  width: 100%;
}

.upload-dragger :deep(.el-upload),
.upload-dragger :deep(.el-upload-dragger) {
  width: 100%;
}

.list-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}
</style>
