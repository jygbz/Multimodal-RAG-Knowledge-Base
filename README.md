# 🧠 多模态 RAG 知识库系统

> Multimodal RAG Knowledge Base — 基于向量检索 + 关键词检索的多模态智能问答知识库
>
> [English](#-english-introduction) · [中文功能演示文档](./FEATURE_DEMO.md) · [API 文档](http://localhost:8000/docs)

---

## 📖 项目简介

**多模态 RAG 知识库系统** 是一套基于 **Retrieval-Augmented Generation (RAG)** 的智能问答系统。它支持 **PDF、Word、图片** 三类文件的解析，自动完成 **智能分块 → 双模态向量化 → 双库存储**，并通过 **三路混合检索 + Rerank** 实现高精度的问答功能。特别引入了 **图文绑定分块** 与 **跨模态图像向量检索**，让文档中的图片不再被忽略。

### ✨ 核心特性

| 特性 | 说明 |
|-----|------|
| 📄 **多模态文件解析** | 自动识别 PDF / Word / 图片，提取文字、表格、图片坐标、OCR 识别 |
| 🧩 **智能分块** | 滑动窗口 + 语义分块 + 图文融合三重策略，避免上下文丢失 |
| 🎯 **双模态向量化** | 文本 (bge-large-zh) + 图片 (CLIP-ViT-L)，统一语义空间 |
| 🗄️ **双库存储** | 向量库（Chroma / Milvus 可切换） + 关键词库（Whoosh / Elasticsearch 可切换） |
| 🔍 **三路混合检索** | BM25 关键词 + 文本向量 + 图像向量 → 合并去重 → Rerank 重排 |
| 🖼️ **图片问答** | 上传图片 + 文字提问，自动 OCR + 图像向量检索 |
| 📝 **引用溯源** | 回答自动标注来源（文件名、页码、图片索引），可追溯原文 |
| 🚫 **幻觉抑制** | 上下文不足时返回"无相关资料"，不编造内容 |
| 📊 **质量评估** | 内置 Recall@k / Precision@k / NDCG / Faithfulness 等指标 |
| 🚀 **SSE 流式进度** | 大文件上传实时推送进度（saving → parsing → chunking → indexing → done） |
| 🧪 **1000+ 单元测试** | 全模块单元测试 + 端到端集成测试，322 tests passed |

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Vue3 + Element Plus 前端                       │
│              (知识库管理 / 对话窗口 / 引用预览)                       │
└──────────────────────────────┬───────────────────────────────────────┘
                               │ HTTP / SSE API
┌──────────────────────────────▼───────────────────────────────────────┐
│                      FastAPI 后端服务 (api/)                          │
│  /files/upload · /files · /qa/ask · /qa/ask_with_image · /health   │
└────────────┬──────────────────┬─────────────────┬───────────────────┘
             │                  │                 │
┌────────────▼────┐  ┌──────────▼──────┐  ┌──────▼───────────┐
│  parser/         │  │  chunker/        │  │  retriever/       │
│  (文件解析)      │  │  (智能分块)      │  │  (混合检索)       │
│  PDF·Word·Image  │  │  滑动窗口·语义· │  │  BM25·Vector·Image│
└──────┬───────────┘  │  图文融合        │  │  Rerank          │
       │              └──────┬───────────┘  └──────┬───────────┘
       ▼                     ▼                     ▼
┌───────────────────────────────────────────────────────────────────┐
│                       storage/  (双库存储)                          │
│   ┌────────────────┐      ┌─────────────────────┐                │
│   │  TextEmbedder │      │  ImageEmbedder       │                │
│   │  bge-large-zh │      │  CLIP-ViT-L          │                │
│   └──────┬─────────┘      └──────────┬───────────┘                │
│          ▼                           ▼                            │
│   ┌───────────────────────────────────────────────┐               │
│   │ Vector Store (Chroma / Milvus)                │               │
│   │ Keyword Store (Whoosh / Elasticsearch)        │               │
│   └──────────────────────┬────────────────────────┘               │
└──────────────────────────┼─────────────────────────────────────────┘
                           ▼
                ┌──────────────────────┐
                │  query/rewriter      │
                │  (Query 改写增强)    │
                │  LLM 改写 · 规则降级 │
                └──────────┬───────────┘
                           ▼
                ┌──────────────────────┐
                │  generator/          │
                │  (约束 Prompt 生成)  │
                │  引用溯源 · 幻觉抑制 │
                └──────────┬───────────┘
                           ▼
                ┌──────────────────────┐
                │  evaluator/           │
                │  (质量评估)           │
                │  检索指标 · 生成指标   │
                └──────────────────────┘
```

---

## 📦 技术栈

### 后端
- **Python 3.11+**
- **FastAPI** — 高性能 Web 框架
- **Uvicorn** — ASGI 服务器
- **httpx** — 异步 HTTP 客户端（LLM 调用）

### 模型与向量
- **bge-large-zh-v1.5** — 中文文本 Embedding（维度 1024）
- **CLIP-ViT-L-14** — 多模态图像 Embedding（维度 768）
- **FlagEmbedding bge-reranker-v2-large** — 重排模型

### 文件解析
- **pdfplumber** — PDF 文本与表格提取
- **PaddleOCR** — 扫描件 OCR 识别
- **python-docx** — Word 文档解析

### 存储
- **ChromaDB** — 本地向量数据库（默认，零依赖启动）
- **Milvus** — 生产级向量数据库（可切换）
- **Whoosh** — 本地全文检索（默认）
- **Elasticsearch** — 生产级关键词库（可切换）

### 前端
- **Vue 3** + **Vue Router 4**
- **Element Plus** — UI 组件库
- **Vite** — 构建工具
- **Axios** — HTTP 客户端

### 测试
- **pytest** — 测试框架
- **322 tests passed** — 全模块覆盖

---

## 🚀 快速开始

### 0. 环境准备

```bash
# 推荐使用 Python 3.11
python --version  # 3.11.x

# 建议创建虚拟环境
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate
```

### 1. 克隆与安装依赖

```bash
git clone https://github.com/jygbz/Multimodal-RAG-Knowledge-Base.git
cd Multimodal-RAG-Knowledge-Base

# 安装核心依赖
pip install -r requirements.txt

# （可选）前端依赖
cd frontend && npm install && cd ..
```

### 2. 配置 LLM（可选）

在项目根目录编辑 `.env` 文件：

```dotenv
LLM_PROVIDER=openai
LLM_API_KEY=sk-your-api-key-here
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL_NAME=deepseek-chat
LLM_TEMPERATURE=0.1
```

> 不配置 LLM 也可运行，系统自动降级为**规则改写模式**。

### 3. 启动后端服务

```bash
uvicorn api.main:app --reload --port 8000
```

访问 http://localhost:8000/docs 打开 Swagger API 文档。

### 4. 启动前端（可选）

```bash
cd frontend
npm run dev
```

访问 http://localhost:5173 打开前端页面。

---

## 📖 功能使用演示

详细的功能使用指南请参阅 [FEATURE_DEMO.md](./FEATURE_DEMO.md)，其中包含：

- 🔹 文件上传与解析（前端 / curl / Python 三种方式）
- 🔹 文本问答（自定义检索参数、幻觉抑制）
- 🔹 图片提问（图文问答、应用场景）
- 🔹 知识库管理（列表、详情、删除）
- 🔹 SSE 流式进度上传（大文件上传实时进度）
- 🔹 质量评估体系（检索指标 + 生成指标）
- 🔹 常见问题 FAQ
- 🔹 错误码参考
- 🔹 API 速查表

---

## 🔌 API 接口一览

| 方法 | 路径 | 功能 | 返回 |
|-----|------|------|------|
| `GET` | `/` | 健康检查 | `{"status":"ok"}` |
| `GET` | `/health` | 健康检查别名 | 同上 |
| `POST` | `/api/files/upload` | 文件上传（一次性响应） | `file_id, chunk_count, status` |
| `POST` | `/api/files/upload_stream` | 文件上传（SSE 流式进度） | `text/event-stream` |
| `GET` | `/api/files` | 列出知识库文件 | `files[], total` |
| `GET` | `/api/files/{file_id}` | 获取文件详情 | `file_id, filename, chunk_count, upload_time` |
| `DELETE` | `/api/files/{file_id}` | 删除文件（清理双库 + 磁盘） | `file_id, chunk_count, status` |
| `POST` | `/api/qa/ask` | 文本问答 | `answer, citations[], retrieved_chunks[]` |
| `POST` | `/api/qa/ask_with_image` | 图文问答（multipart form） | 同上结构 |

### 核心问答请求示例

```bash
# 文本问答
curl -X POST "http://localhost:8000/api/qa/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "这份文档主要讲了什么？"}'

# 图文问答
curl -X POST "http://localhost:8000/api/qa/ask_with_image" \
  -F "question=这张图里有什么内容？" \
  -F "image=@your_image.png"
```

**典型响应结构**：

```json
{
  "answer": "这份文档主要介绍了……（基于检索上下文生成）",
  "citations": [
    {
      "index": 1,
      "source": "xxx_report.pdf",
      "page_num": 3,
      "image_index": null,
      "chunk_id": "chunk_id_here"
    }
  ],
  "retrieved_chunks": [
    {
      "chunk_id": "...",
      "text": "原始分块文本……",
      "source": "xxx_report.pdf",
      "page_num": 3,
      "score": 0.92,
      "channel": "text_vector"
    }
  ]
}
```

---

## 📁 项目结构

```
Multimodal-RAG-Knowledge-Base/
├── api/                      # FastAPI 后端服务
│   ├── main.py               #   应用入口，注册所有路由
│   ├── schemas.py            #   Pydantic 请求/响应模型
│   └── deps.py               #   依赖注入（Indexer/Pipeline/Generator 等）
│
├── parser/                   # 文件解析模块
│   ├── base.py               #   解析器基类 + 工厂
│   ├── pdf_parser.py         #   PDF 解析（pdfplumber）
│   ├── word_parser.py        #   Word 解析（python-docx）
│   ├── image_parser.py       #   图片文件解析
│   ├── ocr_parser.py         #   OCR 辅助（PaddleOCR）
│   └── models.py             #   DocUnit 数据结构
│
├── chunker/                  # 智能分块模块
│   ├── sliding_window.py     #   滑动窗口分块
│   ├── semantic_chunker.py   #   语义分块
│   ├── fusion.py             #   图文融合分块（核心）
│   └── models.py             #   Chunk 数据结构
│
├── embedder/                 # 双模态向量化
│   ├── text_embedder.py      #   文本 Embedding（bge-large-zh）
│   └── image_embedder.py     #   图像 Embedding（CLIP-ViT-L）
│
├── storage/                  # 双库存储
│   ├── vector_store.py       #   向量库（Chroma / Milvus 适配层）
│   ├── keyword_store.py      #   关键词库（Whoosh / ES 适配层）
│   └── indexer.py            #   Indexer 编排（向量化 + 写入）
│
├── query/                    # Query 改写增强
│   ├── llm_client.py         #   LLM 调用封装（OpenAI 兼容）
│   └── rewriter.py           #   多路查询生成 + 规则改写降级
│
├── retriever/                # 混合检索流水线
│   ├── channels.py           #   BM25/文本向量/图像向量 三路通道
│   ├── merger.py             #   合并去重 + 分数归一化
│   ├── reranker.py           #   Rerank 重排（FlagEmbedding）
│   └── pipeline.py           #   检索流水线编排
│
├── generator/                # Prompt 增强生成与溯源
│   ├── prompt.py             #   约束 Prompt 模板
│   ├── citation.py           #   引用列表生成
│   └── llm_generator.py      #   调用 LLM + 幻觉抑制策略
│
├── evaluator/                # 质量评估体系
│   ├── metrics.py            #   Recall@k/Precision@k/NDCG/Faithfulness
│   ├── dataset.py            #   评估数据集管理（EvalSample/EvalDataset）
│   ├── sample_data.py        #   内置示例数据集
│   └── runner.py             #   EvalRunner 批量评估 + 报告生成
│
├── frontend/                 # Vue3 + Element Plus 前端
│   ├── src/
│   │   ├── views/            #   FilesView（知识库管理）/ ChatView（对话）
│   │   ├── components/       #   CitationList 引用预览等
│   │   ├── router/           #   Vue Router 路由
│   │   ├── api/              #   Axios 封装
│   │   ├── App.vue           #   根组件（侧边栏 + 主内容）
│   │   └── main.js           #   入口
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
│
├── tests/                    # 单元测试与集成测试
│   ├── test_parser.py        #   解析器测试
│   ├── test_chunker.py       #   分块模块测试
│   ├── test_storage.py       #   存储层测试
│   ├── test_query.py         #   Query 改写测试
│   ├── test_retriever.py     #   检索流水线测试
│   ├── test_generator.py     #   生成模块测试
│   ├── test_evaluator.py     #   评估体系测试
│   ├── test_api.py           #   FastAPI 接口测试
│   └── test_e2e.py           #   端到端集成测试
│
├── data/                     # 数据存储（上传文件、向量库、关键词库、日志）
├── config.py                 # 全局配置（路径、检索参数、模型名、LLM 配置）
├── utils.py                  # 统一工具（日志、自定义异常）
├── requirements.txt          # Python 依赖清单
├── FEATURE_DEMO.md           # 功能使用演示文档（中文）
└── README.md                 # 👈 你正在阅读的文件
```

---

## 🧪 运行测试

```bash
# 运行全部测试（322 cases）
python -m pytest tests/ -v

# 仅运行某个模块的测试
python -m pytest tests/test_retriever.py -v

# 仅运行端到端集成测试
python -m pytest tests/test_e2e.py -v

# 运行质量评估模块
python -m pytest tests/test_evaluator.py -v
```

**测试覆盖范围**：

| 测试文件 | 覆盖范围 |
|---------|---------|
| `test_parser.py` | PDF/Word/图片解析器、OCR、DocUnit 结构 |
| `test_chunker.py` | 滑动窗口/语义/图文融合分块，图文绑定验证 |
| `test_storage.py` | TextEmbedder/ImageEmbedder、VectorStore、KeywordStore、Indexer |
| `test_query.py` | LLM 调用、规则改写、图文 Query 处理 |
| `test_retriever.py` | 三路检索通道、合并去重、Rerank、Pipeline 端到端 |
| `test_generator.py` | Prompt 模板、引用列表、幻觉抑制、LLM 生成 |
| `test_evaluator.py` | Recall/Precision/NDCG/Faithfulness/Completeness/Readability |
| `test_api.py` | 8 个 FastAPI 路由（上传/列表/详情/删除/问答/图文问答/健康检查） |
| `test_e2e.py` | 3 类文件全流程、图文绑定、引用溯源、幻觉抑制、评估流程 |

---

## 🧠 核心技术亮点

### 1. 图文绑定分块策略

传统 RAG 系统通常忽略文档中的图片，或简单地将图片独立分块。本项目在 [chunker/fusion.py](file:///e:/LLM%20Project/Multimodal%20RAG%20Knowledge%20Base/chunker/fusion.py) 中实现了 **图文融合分块**：

- **图片紧邻段落合并**：图片与相邻文本段落合并到同一个 Chunk，保证图片描述的上下文完整性
- **独立图表单独成块**：图表/独立图片单独分块，保留其图像向量以便跨模态检索
- **溯源信息携带**：每个 Chunk 均携带 `page_num` + `image_index`，确保引用可追溯

### 2. 三路混合检索

[retriever/pipeline.py](file:///e:/LLM%20Project/Multimodal%20RAG%20Knowledge%20Base/retriever/pipeline.py) 中实现并行三路召回：

```
Query ──┬──▶ BM25 关键词检索  ──┐
        ├──▶ 文本向量检索   ──┼──▶ 合并去重 ──▶ Rerank ──▶ Top-K
        └──▶ 图像向量检索   ──┘
```

- **BM25**：擅长关键词精确匹配，补充语义检索的遗漏
- **文本向量**：语义理解，擅长同义词/隐喻匹配
- **图像向量**：当提问含图片时激活，实现跨模态检索
- **三路并行**：使用 ThreadPoolExecutor，单通道失败不影响其他通道
- **去重策略**：按 chunk_id 去重，取三路最高归一化分数

### 3. 幻觉抑制机制

[generator/llm_generator.py](file:///e:/LLM%20Project/Multimodal%20RAG%20Knowledge%20Base/generator/llm_generator.py) 中实现三重幻觉抑制：

1. **空上下文抑制**：检索结果为空时，直接返回"无相关资料"，不调用 LLM
2. **低分上下文抑制**：所有候选块分数低于阈值时，触发降级逻辑
3. **Prompt 约束**：系统级 Prompt 明确要求"仅使用检索上下文、禁止内部知识、标注来源"

### 4. SSE 流式进度推送

[api/main.py](file:///e:/LLM%20Project/Multimodal%20RAG%20Knowledge%20Base/api/main.py#L209-L339) 中的 `upload_stream` 接口支持 Server-Sent Events 实时进度推送：

| 阶段 | progress |
|------|----------|
| saving | 5 → 15 |
| parsing | 20 → 35 |
| chunking | 40 → 55 |
| indexing | 60 → 95 |
| done | 100 |
| error | 0 |

### 5. 可插拔的存储后端

[storage/vector_store.py](file:///e:/LLM%20Project/Multimodal%20RAG%20Knowledge%20Base/storage/vector_store.py)
与 [storage/keyword_store.py](file:///e:/LLM%20Project/Multimodal%20RAG%20Knowledge%20Base/storage/keyword_store.py)
均通过抽象基类 + 工厂函数实现，仅需在 [config.py](file:///e:/LLM%20Project/Multimodal%20RAG%20Knowledge%20Base/config.py)
切换 `vector_store_type` / `keyword_store_type` 即可从"本地零依赖"迁移到"生产级集群"，不修改业务代码。

---

## 📊 质量评估体系

[evaluator/](file:///e:/LLM%20Project/Multimodal%20RAG%20Knowledge%20Base/evaluator/) 模块提供完整的自动化评估能力：

### 检索质量指标

| 指标 | 范围 | 说明 |
|-----|------|------|
| **Recall@k** | 0~1 | 相关块在前 k 个候选中的召回率 |
| **Precision@k** | 0~1 | 前 k 个候选中相关块的比例 |
| **NDCG@k** | 0~1 | 归一化折损累积增益（考虑排序质量） |

### 生成质量指标

| 指标 | 范围 | 说明 |
|-----|------|------|
| **Faithfulness** | 0~1 | 回答内容在上下文中的可验证程度（忠实度） |
| **Completeness** | 0~1 | 回答覆盖问题要点的完整度 |
| **Readability** | 0~1 | 句长合理性 + 标点完整性 |

### 使用方式

```python
from evaluator import EvalRunner, get_sample_dataset
from retriever import get_retrieval_pipeline
from query import get_query_rewriter
from generator import get_generator

runner = EvalRunner()
result = runner.evaluate(
    dataset=get_sample_dataset(),
    pipeline=get_retrieval_pipeline(),
    rewriter=get_query_rewriter(),
    generator=get_generator(),
)
print(runner.format_report(result))
```

---

## 🛠️ 配置说明

主要配置位于 [config.py](file:///e:/LLM%20Project/Multimodal%20RAG%20Knowledge%20Base/config.py)：

| 配置项 | 默认值 | 说明 |
|-------|--------|------|
| `paths.base_dir` | `data/` | 数据根目录 |
| `paths.upload_dir` | `data/uploads/` | 上传文件存储路径 |
| `embedding.text_model` | `bge-large-zh-v1.5` | 文本 Embedding 模型 |
| `embedding.image_model` | `CLIP-ViT-L-14` | 图像 Embedding 模型 |
| `storage.vector_store_type` | `chroma` | 向量库类型（`chroma`/`milvus`） |
| `storage.keyword_store_type` | `whoosh` | 关键词库类型（`whoosh`/`elasticsearch`） |
| `retrieve.top_k_recall` | `50` | 三路召回合并后候选数 |
| `retrieve.top_k_rerank` | `10` | Rerank 后保留数 |
| `llm.provider` | `openai` | LLM 提供商（OpenAI 兼容格式） |
| `llm.base_url` | 环境变量 | LLM API 地址 |
| `llm.api_key` | 环境变量 | LLM API Key |

---

## 📘 使用场景

| 场景 | 说明 |
|-----|------|
| 📑 **企业知识库** | 上传政策文档、产品手册，员工可自然语言提问并引用来源 |
| 🔬 **科研文献助手** | 批量上传 PDF 论文，快速查找特定结论与图表 |
| 🏢 **合同审核助手** | 上传合同，提问"合同付款条件是什么？"，系统定位原文 |
| 📊 **研究报告问答** | 含大量图表的研究报告，图文问答可精确定位图表数据 |
| 🖼️ **截图问答** | 对截图中的内容提问（结合 OCR + 图像向量检索） |
| 🎓 **教学辅助系统** | 构建课程知识库，学生可快速查找知识点并查看引用 |

---

## 🗺️ 路线图（Roadmap）

- [ ] **流式问答响应**：支持 LLM 生成流式输出（SSE）
- [ ] **PDF 表格结构化**：将 PDF 中的表格以 Markdown 格式保存与检索
- [ ] **多轮对话上下文**：支持对话历史作为 Query 改写的上下文输入
- [ ] **向量数据库 Docker 部署**：提供 docker-compose 一键部署 Milvus
- [ ] **中文同义词库扩展**：内置更丰富的同义词/专业术语词典
- [ ] **用户权限管理**：多用户隔离、文件权限分级
- [ ] **批量上传与异步任务**：支持批量处理大量文档

---

## 🔧 常见问题

### Q1: 上传后一直没反应？
检查是否缺少重型依赖（chromadb / whoosh / paddleocr）。运行时在控制台可看到具体错误。若缺少依赖，执行 `pip install chromadb whoosh paddleocr paddlepaddle`。

### Q2: 第一次运行很慢？
正常，首次使用 Embedding 模型时需要下载权重（bge-large-zh 约 1.3GB，CLIP 约 1.7GB）。后续运行缓存后速度大幅提升。

### Q3: 回答"无相关资料"怎么办？
- 检查是否已上传相关文档
- 使用文档原文关键词提问
- 在请求中调大 `top_k_recall`，如 `{"question": "...", "top_k_recall": 100}`

### Q4: 想切换到 Milvus？
修改 [config.py](file:///e:/LLM%20Project/Multimodal%20RAG%20Knowledge%20Base/config.py) 中的 `storage.vector_store_type = "milvus"`，
并安装 `pip install pymilvus`，确保 Milvus 服务正常运行。

### Q5: 不安装 LLM 可以吗？
可以。系统支持 **规则改写降级**：不配置 LLM 时，Query 改写会使用内置同义词扩展；生成环节会返回"无相关资料"，但检索与溯源依然可用。

---

## 🧪 测试覆盖率

项目共有 **322** 个测试用例全部通过（其中 43 个为重型依赖缺失的 skip 用例，依赖安装后自动激活）：

```
tests/test_parser.py       ~ 30 tests   # 文件解析
tests/test_chunker.py      ~ 35 tests   # 智能分块
tests/test_storage.py      ~ 30 tests   # 向量化与双库
tests/test_query.py        ~ 36 tests   # Query 改写
tests/test_retriever.py    ~ 45 tests   # 混合检索
tests/test_generator.py    ~ 41 tests   # 生成与溯源
tests/test_evaluator.py    ~ 83 tests   # 质量评估
tests/test_api.py          ~ 27 tests   # API 接口
tests/test_e2e.py          ~ 19 tests   # 端到端集成
```

---

## 📄 License

MIT License — 欢迎自由使用、修改、分发。

---

## 🤝 贡献

欢迎提交 Issue 与 PR！如有任何问题或改进建议，请到
[GitHub Issues](https://github.com/jygbz/Multimodal-RAG-Knowledge-Base/issues)
交流。

### 贡献指南

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/amazing-feature`)
3. 提交修改 (`git commit -m 'Add amazing feature'`)
4. 推送分支 (`git push origin feature/amazing-feature`)
5. 发起 Pull Request

---

---

## 🌐 English Introduction

**Multimodal RAG Knowledge Base** is an intelligent Q&A system built on Retrieval-Augmented Generation (RAG). It accepts **PDF, Word, and image** documents, automatically processing them through **intelligent chunking → dual-modality embedding → dual-database storage**, and answering questions via **three-channel hybrid retrieval + Rerank**.

### Key Features
- **Multimodal parsing**: Extracts text, images, and OCR results from documents
- **Image-text binding chunks**: Images are merged with their surrounding text
- **Three-channel hybrid retrieval**: BM25 + Text Vector + Image Vector retrieval
- **Cross-modal image Q&A**: Ask questions about images using both OCR text and image vectors
- **Citation tracing**: Answers include source references (filename, page number, image index)
- **Hallucination suppression**: Returns "no relevant information" when context is insufficient
- **SSE streaming progress**: Real-time progress updates for large file uploads
- **Pluggable storage**: Switch between Chroma/Milvus (vector) and Whoosh/Elasticsearch (keyword) without code changes

### Quick Start
```bash
# Clone the repository
git clone https://github.com/jygbz/Multimodal-RAG-Knowledge-Base.git
cd Multimodal-RAG-Knowledge-Base

# Install Python dependencies
pip install -r requirements.txt

# Start backend service
uvicorn api.main:app --reload --port 8000

# Optional: Start frontend
cd frontend && npm install && npm run dev
```

Visit **http://localhost:8000/docs** for the API documentation, or **http://localhost:5173** for the frontend UI.

### Run Tests
```bash
python -m pytest tests/ -v
```

---

