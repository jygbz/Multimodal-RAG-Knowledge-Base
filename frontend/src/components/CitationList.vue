<script setup>
import { ref } from 'vue'

// 引用列表 props
defineProps({
  citations: {
    type: Array,
    default: () => [],
  },
})

// 默认展开项（默认全部折叠）
const activeNames = ref([])

// 构造引用摘要文本：[1]《xxx.pdf》第3页 图表1
function buildSummary(c) {
  const parts = [`[${c.index}]`]
  // 来源文件名
  parts.push(`《${c.source || '未知文件'}》`)
  // 页码
  if (c.page_num != null) {
    parts.push(`第${c.page_num}页`)
  }
  // 图片编号
  if (c.image_index != null) {
    parts.push(`图表${c.image_index}`)
  }
  return parts.join(' ')
}
</script>

<template>
  <div class="citation-list">
    <div v-if="!citations.length" class="empty-tip">暂无引用</div>

    <el-collapse v-else v-model="activeNames" accordion>
      <el-collapse-item
        v-for="c in citations"
        :key="c.index"
        :name="c.index"
      >
        <!-- 折叠头：引用摘要 -->
        <template #title>
          <span class="citation-summary">{{ buildSummary(c) }}</span>
        </template>

        <!-- 展开内容：引用详情 -->
        <div class="citation-detail">
          <div class="detail-row">
            <span class="detail-label">来源文件：</span>
            <span class="detail-value">{{ c.source || '-' }}</span>
          </div>
          <div class="detail-row">
            <span class="detail-label">页码：</span>
            <span class="detail-value">{{ c.page_num != null ? c.page_num : '-' }}</span>
          </div>
          <div class="detail-row">
            <span class="detail-label">图片编号：</span>
            <span class="detail-value">{{ c.image_index != null ? c.image_index : '-' }}</span>
          </div>
          <div class="detail-row">
            <span class="detail-label">分块 ID：</span>
            <span class="detail-value mono">{{ c.chunk_id || '-' }}</span>
          </div>
        </div>
      </el-collapse-item>
    </el-collapse>
  </div>
</template>

<style scoped>
.citation-list {
  width: 100%;
}

.empty-tip {
  color: #909399;
  font-size: 13px;
  padding: 4px 0;
}

.citation-summary {
  font-size: 13px;
  color: #1890ff;
}

.citation-summary:hover {
  text-decoration: underline;
}

.citation-detail {
  padding: 4px 0 8px 0;
}

.detail-row {
  display: flex;
  font-size: 13px;
  line-height: 1.8;
  color: #595959;
}

.detail-label {
  width: 90px;
  color: #8c8c8c;
  flex-shrink: 0;
}

.detail-value {
  word-break: break-all;
}

.detail-value.mono {
  font-family: 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace;
  font-size: 12px;
  color: #595959;
}
</style>
