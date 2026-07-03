# 多模态 RAG 知识库 · 功能使用演示文档

> 版本：1.0.0 · 最后更新：2026-06-19

---

## 目录

1. [系统概览](#1-系统概览)
2. [快速上手：3 步体验完整流程](#2-快速上手3-步体验完整流程)
3. [功能演示一：文件上传与解析](#3-功能演示一文件上传与解析)
4. [功能演示二：文本问答](#4-功能演示二文本问答)
5. [功能演示三：图片提问（图文问答）](#5-功能演示三图片提问图文问答)
6. [功能演示四：知识库管理](#6-功能演示四知识库管理)
7. [功能演示五：SSE 流式进度上传](#7-功能演示五sse-流式进度上传)
8. [功能演示六：质量评估（可选）](#8-功能演示六质量评估可选)
9. [常见问题 FAQ](#9-常见问题-faq)
10. [错误码参考](#10-错误码参考)

---

## 1. 系统概览

### 1.1 系统架构

本项目是一个**支持 PDF、Word、图片三类文件的多模态 RAG 知识库系统**，采用模块化分层架构：

```
┌─────────────────────────────────────────────────────┐
│                  Vue3 + Element Plus 前端            │
└──────────┬──────────────────────────┬───────────────┘
           │ HTTP / SSE              │
     ┌─────▼──────────────────────────▼─────┐
     │         FastAPI 后端服务 (api)         │
     └──┬──────────┬──────────┬──────────┬───┘
        │          │          │          │
   ┌────▼────┐ ┌───▼────┐ ┌──▼─────┐ ┌──▼──────┐
   │ parser  │ │chunker │ │retriever│ │generator│
   │ 多模态  │ │ 智能分 │ │ 混合检索 │ │ 约束生 │
   │ 文件解析 │ │ 块     │ │ Rerank  │ │ 成溯源 │
   └────┬────┘ └────┬───┘ └────┬────┘ └────┬─────┘
        │          │          │            │
   ┌────▼────┐ ┌───▼────────┬▼───────────┬▼──────┐
   │embedder│ │storage:vector (Chroma/Milvus) │
   │ 向量化 │ │storage:keyword (Whoosh/ES)    │
   └────────┘ └────────────────────────────┘
```

### 1.2 支持的文件类型

| 文件类型 | 扩展名 | 解析方式 |
|---------|--------|----------|
| PDF | `.pdf` | 原生文字提取 + 扫描件 OCR 自动降级 |
| Word | `.docx` | 正文段落 + 内嵌图片提取 |
| 图片 | `.png` / `.jpg` / `.jpeg` / `.bmp` | OCR 文字提取 + 图像向量化 |

### 1.3 核心功能矩阵

| 功能 | 说明 | 相关模块 |
|-----|------|----------|
| 多模态文件解析 | 自动识别文件类型并提取文字、图片、表格 | [parser/](file:///e:/LLM%20Project/Multimodal%20RAG%20Knowledge%20Base/parser) |
| 智能分块 | 图文绑定、语义分块、滑动窗口三重策略 | [chunker/](file:///e:/LLM%20Project/Multimodal%20RAG%20Knowledge%20Base/chunker) |
| 双模态向量化 | 文本 (bge-large-zh) + 图片 (CLIP-ViT-L) | [embedder/](file:///e:/LLM%20Project/Multimodal%20RAG%20Knowledge%20Base/embedder) |
| 双库存储 | 向量库 + 关键词库，支持多后端切换 | [storage/](file:///e:/LLM%20Project/Multimodal%20RAG%20Knowledge%20Base/storage) |
| 混合检索 | BM25 + 文本向量 + 图像向量三路召回 → Rerank | [retriever/](file:///e:/LLM%20Project/Multimodal%20RAG%20Knowledge%20Base/retriever) |
| 约束生成 | Prompt 限定上下文、禁用内部知识、强制溯源 | [generator/](file:///e:/LLM%20Project/Multimodal%20RAG%20Knowledge%20Base/generator) |
| 图片问答 | 上传图片提问，系统自动做 OCR + 图像向量检索 | [query/](file:///e:/LLM%20Project/Multimodal%20RAG%20Knowledge%20Base/query) |
| 质量评估 | 检索指标 + 生成指标自动评测 | [evaluator/](file:///e:/LLM%20Project/Multimodal%20RAG%20Knowledge%20Base/evaluator) |

### 1.4 运行环境要求

| 组件 | 推荐版本 | 说明 |
|-----|----------|------|
| Python | 3.10+ | 3.11 更佳 |
| 内存 | ≥ 16GB | 模型加载需要 |
| GPU（可选） | NVIDIA RTX 2060+ | 有则大幅加速向量化 |
| Node.js | 18+ | 仅前端需要 |

---

## 2. 快速上手：3 步体验完整流程

### 步骤 1：安装依赖

```bash
cd "e:/LLM Project/Multimodal RAG Knowledge Base"

# 后端依赖
pip install -r requirements.txt

# 前端依赖（如需要）
cd frontend && npm install && cd ..
```

### 步骤 2：配置 LLM

在项目根目录创建 `.env` 文件（已存在则编辑）：

```
LLM_PROVIDER=openai
LLM_API_KEY=sk-your-api-key-here
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL_NAME=deepseek-chat
LLM_TEMPERATURE=0.1
```

> **说明**：如果不配置 LLM，系统会自动使用**规则改写模式**作为降级方案，
> 依然可以完成上传→检索→返回结果的流程，只是 Query 改写不会使用 LLM 优化，
> 回答内容也需依赖真实的 LLM 生成调用。

### 步骤 3：启动服务

```bash
# 启动后端（默认端口 8000）
uvicorn api.main:app --reload --port 8000

# 另开终端启动前端（如需）
cd frontend && npm run dev
```

启动后访问：
- **后端健康检查**：http://localhost:8000/health
- **后端 API 文档**：http://localhost:8000/docs
- **前端页面**：http://localhost:5173

### 步骤 4（可选）：体验完整流程

准备任意 PDF / Word / 图片文件，然后通过 [前端](http://localhost:5173) 或 [API 文档](http://localhost:8000/docs)
体验"上传 → 提问 → 查看引用"的完整流程。

---

## 3. 功能演示一：文件上传与解析

### 3.1 功能说明

上传文件即触发完整的流水线：
**文件接收 → 格式解析 → 智能分块 → 双模态向量化 → 双库写入**

### 3.2 使用示例

#### 方式 A：通过前端页面（推荐）

1. 启动前端后访问 http://localhost:5173
2. 进入「知识库管理」页面
3. 拖拽文件到上传区或点击选择文件
4. 实时查看上传进度，直到看到"处理完成"提示
5. 文件自动出现在知识库列表中

#### 方式 B：通过 curl 命令

```bash
# 上传 PDF
curl -X POST "http://localhost:8000/api/files/upload" \
  -F "file=@/path/to/your/document.pdf"

# 上传 Word
curl -X POST "http://localhost:8000/api/files/upload" \
  -F "file=@/path/to/your/report.docx"

# 上传图片
curl -X POST "http://localhost:8000/api/files/upload" \
  -F "file=@/path/to/your/screenshot.png"
```

**成功响应**：

```json
{
  "file_id": "7a1f9e2d5c3b4a8da6e8f5c7d2a9b1c3",
  "filename": "document.pdf",
  "chunk_count": 42,
  "status": "success"
}
```

| 字段 | 说明 |
|-----|------|
| `file_id` | 唯一标识，后续删除/查询需要 |
| `chunk_count` | 文件被拆分为多少个知识块 |
| `status` | 处理状态 |

#### 方式 C：通过 Python 脚本

```python
import requests

with open("document.pdf", "rb") as f:
    resp = requests.post(
        "http://localhost:8000/api/files/upload",
        files={"file": ("document.pdf", f, "application/pdf")},
    )

data = resp.json()
print(f"✅ 上传成功！file_id: {data['file_id']}, 分块数: {data['chunk_count']}")
```

### 3.3 解析流程原理（技术透明）

以一份带图片的 PDF 为例，内部流程如下：

```
document.pdf
  │
  ▼
pdfplumber 提取文本 / 表格 / 图片坐标
  │
  ▼
OCR（若检测为扫描件，自动调用 PaddleOCR）
  │
  ▼
DocUnit 列表：每个单元含 (file_id, page_num, text_content, image_binary, source, ...)
  │
  ▼
图文融合分块（图片紧邻段落合并，独立图表单独成块）
  │
  ▼
Chunk 列表：每个含 (text, image_binary, source, page_num, image_index)
  │
  ▼
TextEmbedder → 文本向量
ImageEmbedder → 图片向量（有图片时）
  │
  ▼
向量库 (Chroma / Milvus) + 关键词库 (Whoosh / ES)
```

---

## 4. 功能演示二：文本问答

### 4.1 功能说明

提问后系统自动执行：
**Query 改写（LLM 优化 → 多路查询）→ 混合检索（BM25 + 文本向量 + 图像向量三路召回）→ Rerank → 约束生成**

### 4.2 使用示例

#### 方式 A：前端对话窗口

1. 访问 http://localhost:5173
2. 进入「对话」页面
3. 输入问题，例如：
   - 「这份文档主要讲什么？」
   - 「第 3 页提到的核心观点是什么？」
   - 「关于人工智能，文档里有哪些具体论述？」
4. 系统返回带引用的回答，点击「引用」展开查看来源详情

#### 方式 B：curl 命令

```bash
curl -X POST "http://localhost:8000/api/qa/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "这份文档主要讲什么内容？"}' | jq .
```

**成功响应（结构说明）**：

```json
{
  "answer": "这份文档主要介绍了……（根据检索到的上下文生成的回答）",
  "citations": [
    {
      "index": 1,
      "source": "document.pdf",
      "page_num": 3,
      "image_index": null,
      "chunk_id": "7a1f9e2d...chunk_5"
    }
  ],
  "retrieved_chunks": [
    {
      "chunk_id": "7a1f9e2d...chunk_5",
      "text": "原文段落内容……",
      "source": "document.pdf",
      "page_num": 3,
      "score": 0.92,
      "channel": "text_vector"
    }
  ]
}
```

| 字段 | 说明 |
|-----|------|
| `answer` | AI 生成的回答正文（仅使用检索到的上下文） |
| `citations` | 引用列表，含文件名、页码、图片索引 |
| `retrieved_chunks` | 检索到的候选块摘要（便于调试） |
| `channel` | 检索通道标识：bm25 / text_vector / image_vector |

#### 方式 C：自定义检索参数

```bash
curl -X POST "http://localhost:8000/api/qa/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "文档第 3 页关于性能优化的具体方案？",
    "top_k_recall": 80,
    "top_k_rerank": 15
  }'
```

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `question` | 必填 | 文本问题 |
| `top_k_recall` | 50 | 三路召回合并后的候选块上限 |
| `top_k_rerank` | 10 | Rerank 后保留用于生成的块数量 |

> **幻觉抑制说明**：若检索到的候选块内容与问题不相关或为空，系统不会编造回答，
> 而是直接返回「暂未检索到与该问题相关的资料」。这是通过 [generator/](file:///e:/LLM%20Project/Multimodal%20RAG%20Knowledge%20Base/generator)
> 中 `LLMGenerator.generate` 的上下文检查实现的。

---

## 5. 功能演示三：图片提问（图文问答）

### 5.1 功能说明

上传一张图片并附文字提问，系统自动：
1. OCR 识别图片中的文字
2. 生成图片的多模态向量
3. 跨模态检索知识库中文字和图片
4. 综合上下文生成回答

### 5.2 使用示例

#### 方式 A：前端对话窗口

1. 进入「对话」页面
2. 点击文字输入框旁的图片上传图标
3. 选择一张图片（如截图、图表照片等）
4. 输入文字问题（如「这张图讲了什么？」）
5. 发送，等待回答（含引用）

#### 方式 B：curl 命令

```bash
curl -X POST "http://localhost:8000/api/qa/ask_with_image" \
  -F "question=这张图表展示了什么数据趋势？" \
  -F "image=@/path/to/your/image.png"
```

**成功响应结构**与文本问答完全一致（包含 `answer` / `citations` / `retrieved_chunks`）。

### 5.3 典型应用场景

| 场景 | 示例问题 |
|-----|----------|
| 文档图片理解 | 「这张流程图的执行顺序是什么？」 |
| 表格解读 | 「这张表格里 2024 年的营收是多少？」 |
| 截图提问 | 「这个界面中的操作步骤有哪些？」 |
| 手写笔记识别 | 「这张手写笔记里提到了哪些要点？」 |

---

## 6. 功能演示四：知识库管理

### 6.1 列出已上传文件

```bash
curl "http://localhost:8000/api/files"
```

**响应**：

```json
{
  "files": [
    {
      "file_id": "7a1f9e2d5c3b4a8da6e8f5c7d2a9b1c3",
      "filename": "document.pdf",
      "chunk_count": 42,
      "upload_time": "2026-06-19T10:30:00.000000",
      "file_path": "data/uploads/7a1f9e2d...pdf"
    }
  ],
  "total": 1
}
```

### 6.2 获取单个文件详情

```bash
curl "http://localhost:8000/api/files/7a1f9e2d5c3b4a8da6e8f5c7d2a9b1c3"
```

### 6.3 删除文件（从双库清除）

```bash
curl -X DELETE "http://localhost:8000/api/files/7a1f9e2d5c3b4a8da6e8f5c7d2a9b1c3"
```

**响应**：

```json
{
  "file_id": "7a1f9e2d5c3b4a8da6e8f5c7d2a9b1c3",
  "chunk_count": 42,
  "status": "deleted"
}
```

> 删除会同时清理向量库、关键词库中的该文件数据，并移除磁盘上的原始文件。

---

## 7. 功能演示五：SSE 流式进度上传

### 7.1 为什么需要流式上传？

上传大型 PDF（数百页）或含大量图片的 Word 时，普通接口需等待所有阶段完成才能响应，
前端体验不佳。SSE（Server-Sent Events）流式进度接口可实时推送各阶段进度。

### 7.2 使用示例

```bash
# 流式上传（注意接收时要持续读取文本流）
curl -N -X POST "http://localhost:8000/api/files/upload_stream" \
  -F "file=@/path/to/your/large_document.pdf"
```

**实时事件流示例**：

```
data: {"stage":"saving","progress":5,"message":"正在接收上传文件...","filename":"large_document.pdf"}

data: {"stage":"saving","progress":15,"message":"文件已保存，准备解析"}

data: {"stage":"parsing","progress":20,"message":"正在解析文档内容..."}

data: {"stage":"parsing","progress":35,"message":"解析完成，提取 258 个内容单元"}

data: {"stage":"chunking","progress":40,"message":"正在进行智能分块..."}

data: {"stage":"chunking","progress":55,"message":"分块完成，共 128 个分块"}

data: {"stage":"indexing","progress":60,"message":"正在向量化并写入知识库..."}

data: {"stage":"indexing","progress":95,"message":"入库完成"}

data: {"stage":"done","progress":100,"message":"处理完成，入库 128 个分块","file_id":"...","chunk_count":128,"status":"success"}
```

**事件阶段一览**：

| stage | progress | 说明 |
|-------|----------|------|
| `saving` | 5 → 15 | 接收并保存上传文件 |
| `parsing` | 20 → 35 | 提取文字/图片 |
| `chunking` | 40 → 55 | 图文融合分块 |
| `indexing` | 60 → 95 | 向量化 + 双库写入 |
| `done` | 100 | 全部完成，返回 file_id |
| `error` | 0 | 某阶段失败，返回错误信息 |

### 7.3 JavaScript 前端调用示例

```javascript
const formData = new FormData();
formData.append("file", fileInput.files[0]);

const resp = await fetch("http://localhost:8000/api/files/upload_stream", {
  method: "POST",
  body: formData,
});

const reader = resp.body.getReader();
const decoder = new TextDecoder("utf-8");

while (true) {
  const { value, done } = await reader.read();
  if (done) break;

  const text = decoder.decode(value, { stream: true });
  text.split("\n\n").filter(Boolean).forEach((chunk) => {
    if (chunk.startsWith("data: ")) {
      const event = JSON.parse(chunk.slice(6));
      console.log(`[${event.stage}] ${event.progress}% - ${event.message}`);
      if (event.stage === "done") {
        console.log("✅ 完成:", event.file_id);
      }
    }
  });
}
```

---

## 8. 功能演示六：质量评估（可选）

系统内置一套评估工具，可对检索质量与生成质量进行自动化度量。

### 8.1 使用示例

```python
from evaluator import EvalDataset, EvalSample, EvalRunner, get_sample_dataset
from retriever import get_retrieval_pipeline
from query import get_query_rewriter
from generator import get_generator

# 1. 使用内置示例数据集
dataset = get_sample_dataset()
print(f"样本数: {len(dataset)}")

# 2. 或自定义数据集
custom_dataset = EvalDataset([
    EvalSample(
        question="文档第 3 页的核心观点是什么？",
        relevant_chunk_ids=["chunk_10", "chunk_11"],  # 标准答案块 id
        expected_answer="文档第 3 页的核心观点是……",
    ),
])

# 3. 运行评估
runner = EvalRunner()
result = runner.evaluate(
    dataset=dataset,
    pipeline=get_retrieval_pipeline(),
    rewriter=get_query_rewriter(),
    generator=get_generator(),
)

# 4. 格式化输出报告
print(runner.format_report(result))
```

### 8.2 评估指标说明

| 维度 | 指标 | 范围 | 说明 |
|-----|------|------|------|
| **检索质量** | Recall@k | 0~1 | 相关块在前 k 个候选中的召回率 |
| **检索质量** | Precision@k | 0~1 | 前 k 个候选中相关块比例 |
| **检索质量** | NDCG@k | 0~1 | 归一化折损累积增益（考虑排序） |
| **生成质量** | Faithfulness | 0~1 | 回答内容在上下文中的可验证程度 |
| **生成质量** | Completeness | 0~1 | 回答覆盖问题要点的完整度 |
| **生成质量** | Readability | 0~1 | 回答句长合理性与标点完整性 |

---

## 9. 常见问题 FAQ

### Q1：上传文件后很久没响应？
**答**：可能原因：
- 文件很大（≥ 50 页 PDF），解析与向量化需要时间 → **使用 SSE 流式上传接口**查看进度
- 首次运行模型需下载权重（bge-large-zh 约 1.3GB，CLIP 约 1.7GB）→ 等待首次下载完成
- 机器无 GPU 且 CPU 性能较弱 → 耐心等待或使用更高配置

### Q2：回答总是「暂未检索到相关资料」？
**答**：检查：
1. 是否已上传文档？调用 `GET /api/files` 查看文件列表
2. 问题是否与文档内容相关？尝试使用文档原文中的关键词提问
3. 可在请求中调大 `top_k_recall` 到 100 以扩大召回范围

### Q3：图片提问时 OCR 识别不准确？
**答**：首次调用会自动尝试加载 PaddleOCR。如果 PaddleOCR 不可用，会记录警告并降级为
仅图像向量检索。确保已执行 `pip install paddleocr paddlepaddle`。

### Q4：前端可以不用吗？只用 API。
**答**：完全可以。所有功能通过 `http://localhost:8000/docs` 的
Swagger UI 可以直接调用测试，无需启动前端。

### Q5：如何切换向量库后端（从 Chroma 到 Milvus）？
**答**：编辑 [config.py](file:///e:/LLM%20Project/Multimodal%20RAG%20Knowledge%20Base/config.py)
中的 `storage.vector_store_type`，支持值：
- `"chroma"`（默认，零依赖启动）
- `"milvus"`（需要先启动 Milvus 服务并安装 `pymilvus`）

关键词库同理：`storage.keyword_store_type` 支持 `"whoosh"`（默认）或 `"elasticsearch"`。

### Q6：可以关闭 LLM 仅做检索演示吗？
**答**：可以。不配置 LLM API Key 即可。此时：
- Query 改写会使用**规则模式**（同义词扩展）
- 生成环节会提示「LLM 未配置，仅返回检索结果」

---

## 10. 错误码参考

| HTTP 状态 | 异常类型 | 常见场景 |
|-----------|---------|---------|
| **400** | ParseError | 文件解析失败、图片为空、问题为空 |
| **404** | - | 文件不存在 / 路径错误 |
| **500** | ChunkError | 分块失败（罕见，通常是解析输出异常） |
| **500** | EmbedError | 向量化失败（模型未下载 / 磁盘空间不足） |
| **500** | StorageError | 双库写入失败 / 删除失败 |
| **500** | RetrieveError | 检索失败（Query 改写异常 / 通道异常） |
| **500** | GenerateError | 生成失败（LLM API 调用失败） |

**错误响应统一格式**：

```json
{
  "detail": "文件解析失败: 不支持的文件格式 .xxx",
  "error_type": "ParseError"
}
```

---

## 11. API 速查表

| 方法 | 路径 | 功能 | 返回结构 |
|-----|------|------|---------|
| `GET` | `/` | 健康检查 | `{"status":"ok"}` |
| `GET` | `/health` | 健康检查（别名） | 同上 |
| `POST` | `/api/files/upload` | 文件上传（一次性响应） | UploadResponse |
| `POST` | `/api/files/upload_stream` | 文件上传（SSE 流式进度） | text/event-stream |
| `GET` | `/api/files` | 列出知识库文件 | FileListResponse |
| `GET` | `/api/files/{file_id}` | 文件详情 | FileDetail |
| `DELETE` | `/api/files/{file_id}` | 删除文件 | DeleteResponse |
| `POST` | `/api/qa/ask` | 文本问答 | QAResponse |
| `POST` | `/api/qa/ask_with_image` | 图文问答 | QAResponse |

### 关键数据结构

**QAResponse（问答接口返回核心结构）**：

```javascript
{
  answer: string,                          // 生成的回答正文
  citations: [                              // 引用列表
    {
      index: number,                        // 引用编号
      source: string,                       // 源文件名
      page_num: number | null,              // 页码
      image_index: number | null,           // 图片索引（若引用图片）
      chunk_id: string                      // 分块 ID
    }
  ],
  retrieved_chunks: [                       // 检索候选块摘要（用于调试）
    {
      chunk_id: string,
      text: string,                         // 原始分块文本
      source: string,
      page_num: number | null,
      image_index: number | null,
      score: number,                        // 相关性分数 (0~1)
      channel: string                       // 召回通道: bm25/text_vector/image_vector
    }
  ]
}
```

---

## 结语

以上演示覆盖了从**文件上传、知识库管理、文本/图文问答、SSE 流式进度、质量评估**的全套功能流程。

建议的上手路径：
1. 先通过前端体验完整的「上传 → 问答 → 查看引用」闭环
2. 再尝试直接调用 `http://localhost:8000/docs` 的 Swagger 接口加深理解
3. 最后按需集成到你的业务系统中

祝使用愉快 ✨
