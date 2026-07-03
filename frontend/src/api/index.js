import axios from 'axios'
import { ElMessage } from 'element-plus'

// 创建 axios 实例，统一 baseURL 与超时配置
const request = axios.create({
  baseURL: '/api',
  timeout: 120000,
})

// 响应拦截器：统一处理错误
request.interceptors.response.use(
  (response) => response.data,
  (error) => {
    // 优先取后端返回的 detail 字段
    const detail =
      error?.response?.data?.detail ||
      error?.response?.data?.message ||
      error.message ||
      '请求失败'
    ElMessage.error(detail)
    return Promise.reject(error)
  },
)

// ============================================================
// 文件管理相关 API
// ============================================================

/**
 * 上传文件（multipart/form-data）
 * @param {File} file 待上传的文件
 * @returns {Promise<{file_id, filename, chunk_count, status}>}
 */
export function uploadFile(file) {
  const formData = new FormData()
  formData.append('file', file)
  return request.post('/files/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
}

/**
 * 上传文件（SSE 流式进度推送）
 * 使用原生 fetch + ReadableStream 解析 SSE 事件，实时回调进度。
 * @param {File} file 待上传的文件
 * @param {(data: {stage, progress, message, filename?}) => void} onProgress 进度回调
 * @returns {Promise<{file_id, filename, chunk_count, status}>} 最终结果（done 事件数据）
 */
export async function uploadFileStream(file, onProgress) {
  const formData = new FormData()
  formData.append('file', file)

  const response = await fetch('/api/files/upload_stream', {
    method: 'POST',
    body: formData,
  })

  if (!response.ok) {
    const text = await response.text().catch(() => '')
    throw new Error(`上传请求失败（HTTP ${response.status}）${text}`)
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let finalResult = null

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })

    // SSE 事件以 \n\n 分隔，逐条解析
    let sepIdx
    while ((sepIdx = buffer.indexOf('\n\n')) !== -1) {
      const eventStr = buffer.slice(0, sepIdx)
      buffer = buffer.slice(sepIdx + 2)
      for (const line of eventStr.split('\n')) {
        if (!line.startsWith('data: ')) continue
        try {
          const data = JSON.parse(line.slice(6))
          if (onProgress) onProgress(data)
          if (data.stage === 'done') {
            finalResult = data
          } else if (data.stage === 'error') {
            throw new Error(data.message || '处理失败')
          }
        } catch (e) {
          // 解析失败或 error 事件，向上抛出
          if (e instanceof SyntaxError) continue
          throw e
        }
      }
    }
  }

  if (!finalResult) {
    throw new Error('上传未正常完成，未收到结束信号')
  }
  return finalResult
}

/**
 * 获取已入库文件列表
 * @returns {Promise<{files: Array, total: number}>}
 */
export function listFiles() {
  return request.get('/files')
}

/**
 * 获取文件详情
 * @param {string} fileId 文件 ID
 * @returns {Promise<{file_id, filename, chunk_count, upload_time, file_path}>}
 */
export function getFileDetail(fileId) {
  return request.get(`/files/${fileId}`)
}

/**
 * 删除文件
 * @param {string} fileId 文件 ID
 * @returns {Promise<{file_id, status, chunk_count}>}
 */
export function deleteFile(fileId) {
  return request.delete(`/files/${fileId}`)
}

// ============================================================
// 问答相关 API
// ============================================================

/**
 * 文本问答
 * @param {string} question 用户问题
 * @returns {Promise<{answer, citations, retrieved_chunks}>}
 */
export function askQuestion(question) {
  return request.post('/qa/ask', { question })
}

/**
 * 图文问答（multipart/form-data）
 * @param {string} question 文本问题
 * @param {File} image 图片文件
 * @returns {Promise<{answer, citations, retrieved_chunks}>}
 */
export function askWithImage(question, image) {
  const formData = new FormData()
  formData.append('question', question)
  formData.append('image', image)
  return request.post('/qa/ask_with_image', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
}

export default {
  uploadFile,
  uploadFileStream,
  listFiles,
  getFileDetail,
  deleteFile,
  askQuestion,
  askWithImage,
}
