"""API 接口测试

使用 FastAPI TestClient 测试所有接口：
  - 健康检查 / 根路径
  - 文件上传（mock parse_file/chunker/indexer）
  - 知识库管理（列表、详情、删除）
  - 文本问答（mock rewriter/pipeline/generator）
  - 图片提问问答（mock 各组件）
  - 异常处理（解析失败、检索失败等返回正确错误码）

FastAPI 未安装时整体 skip。
"""
import importlib.util
import io
from unittest import mock

import pytest

# 探测 FastAPI 是否可用，不可用时跳过所有测试
def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


HAS_FASTAPI = _has_module("fastapi")

pytestmark = pytest.mark.skipif(
    not HAS_FASTAPI,
    reason="fastapi 未安装，跳过 API 接口测试",
)


# 非 FastAPI 依赖可安全导入
from parser.models import DocUnit  # noqa: E402
from chunker.models import Chunk  # noqa: E402
from utils import (  # noqa: E402
    ParseError,
    ChunkError,
    EmbedError,
    StorageError,
    RetrieveError,
    GenerateError,
)

# FastAPI 相关依赖条件导入（未安装时跳过，不影响模块收集）
if HAS_FASTAPI:
    from fastapi.testclient import TestClient  # noqa: E402
    from api.main import create_app  # noqa: E402
    from api.deps import (  # noqa: E402
        FileMeta,
        FileRegistry,
        get_file_registry,
        get_generator,
        get_indexer,
        get_query_rewriter,
        get_retrieval_pipeline,
    )


# ============================================================
# 辅助函数与 mock 工厂
# ============================================================
def _make_doc_unit(file_id="fid1", text="测试文本", page_num=1):
    """构造 DocUnit"""
    return DocUnit(
        file_id=file_id,
        page_num=page_num,
        text_content=text,
        source="test.pdf|/tmp/test.pdf",
    )


def _make_chunk(chunk_id="c1", text="分块文本", file_id="fid1"):
    """构造 Chunk"""
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        source="test.pdf|/tmp/test.pdf",
        page_num=1,
        file_id=file_id,
    )


def _make_candidate(
    chunk_id="c1",
    text="候选文本",
    source="doc.pdf|/tmp/doc.pdf",
    page_num=1,
    image_index=None,
    score=0.9,
    channel="bm25",
):
    """构造检索候选块"""
    return {
        "chunk_id": chunk_id,
        "text": text,
        "source": source,
        "page_num": page_num,
        "image_index": image_index,
        "score": score,
        "channel": channel,
    }


def _make_in_memory_registry():
    """构造纯内存 FileRegistry（不持久化）"""
    return FileRegistry(persist_path=None)


def _make_mock_indexer():
    """构造 mock Indexer"""
    indexer = mock.MagicMock()
    indexer.index = mock.MagicMock()
    indexer.delete_file = mock.MagicMock()
    return indexer


def _make_mock_rewriter(queries=None, image_result=None):
    """构造 mock QueryRewriter"""
    rewriter = mock.MagicMock()
    rewriter.rewrite = mock.MagicMock(return_value=queries or ["改写后的查询"])
    rewriter.rewrite_with_image = mock.MagicMock(
        return_value=image_result or {
            "text_queries": ["图片相关查询"],
            "image_vector": [0.1] * 768,
        }
    )
    return rewriter


def _make_mock_pipeline(candidates=None):
    """构造 mock RetrievalPipeline"""
    pipeline = mock.MagicMock()
    pipeline.retrieve = mock.MagicMock(
        return_value=candidates or [_make_candidate()]
    )
    return pipeline


def _make_mock_generator(answer="这是回答", citations=None):
    """构造 mock LLMGenerator"""
    generator = mock.MagicMock()
    generator.generate = mock.MagicMock(
        return_value={
            "answer": answer,
            "citations": citations or [
                {
                    "index": 1,
                    "source": "doc.pdf",
                    "page_num": 1,
                    "image_index": None,
                    "chunk_id": "c1",
                }
            ],
            "raw_response": answer,
        }
    )
    return generator


@pytest.fixture
def client():
    """构造测试客户端，每个测试使用独立 app 与依赖覆盖"""
    app = create_app()
    # 默认注入内存版 FileRegistry
    registry = _make_in_memory_registry()
    app.dependency_overrides[get_file_registry] = lambda: registry
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def app_with_overrides():
    """构造 app 与依赖覆盖字典，便于测试自定义"""
    app = create_app()
    registry = _make_in_memory_registry()
    app.dependency_overrides[get_file_registry] = lambda: registry
    yield app, registry
    app.dependency_overrides.clear()


@pytest.fixture
def tmp_upload_dir(tmp_path, monkeypatch):
    """将上传目录重定向到临时目录，避免测试污染真实 UPLOAD_DIR"""
    from pathlib import Path
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    # patch api.main._get_upload_dir 返回临时目录
    import api.main as main_module
    monkeypatch.setattr(main_module, "_get_upload_dir", lambda: upload_dir)
    return upload_dir


# ============================================================
# 健康检查 / 根路径测试
# ============================================================
class TestHealthCheck:
    """测试健康检查与根路径"""

    def test_root_returns_ok(self, client):
        """根路径返回 ok"""
        resp = client.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"

    def test_health_returns_ok(self, client):
        """/health 返回 ok"""
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "service" in data
        assert "version" in data


# ============================================================
# 文件上传接口测试
# ============================================================
class TestUploadFile:
    """测试文件上传接口"""

    def test_upload_success(self, app_with_overrides, tmp_upload_dir):
        """上传成功：验证流程编排与返回结构"""
        app, registry = app_with_overrides
        # mock 依赖
        mock_indexer = _make_mock_indexer()
        app.dependency_overrides[get_indexer] = lambda: mock_indexer

        # mock parse_file 与 get_chunker
        doc_units = [_make_doc_unit(text="文本1"), _make_doc_unit(text="文本2")]
        chunks = [_make_chunk("c1"), _make_chunk("c2"), _make_chunk("c3")]
        mock_chunker = mock.MagicMock()
        mock_chunker.chunk = mock.MagicMock(return_value=chunks)

        with mock.patch("parser.parse_file", return_value=doc_units), \
             mock.patch("chunker.get_chunker", return_value=mock_chunker):
            client = TestClient(app)
            # 上传文件
            file_content = b"%PDF-1.4 test content"
            resp = client.post(
                "/api/files/upload",
                files={"file": ("test.pdf", io.BytesIO(file_content), "application/pdf")},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "success"
        assert data["filename"] == "test.pdf"
        assert data["chunk_count"] == 3
        assert data["file_id"]

        # 验证 Indexer.index 被调用
        mock_indexer.index.assert_called_once()
        called_chunks = mock_indexer.index.call_args[0][0]
        assert len(called_chunks) == 3

        # 验证文件元数据已注册
        meta = registry.get(data["file_id"])
        assert meta is not None
        assert meta.filename == "test.pdf"
        assert meta.chunk_count == 3

    def test_upload_parse_error_returns_400(self, app_with_overrides, tmp_upload_dir):
        """解析失败返回 400"""
        app, registry = app_with_overrides
        mock_indexer = _make_mock_indexer()
        app.dependency_overrides[get_indexer] = lambda: mock_indexer

        with mock.patch("parser.parse_file", side_effect=ParseError("解析失败")):
            client = TestClient(app)
            resp = client.post(
                "/api/files/upload",
                files={"file": ("bad.pdf", io.BytesIO(b"bad"), "application/pdf")},
            )

        assert resp.status_code == 400
        data = resp.json()
        assert "解析失败" in data["detail"]
        assert data["error_type"] == "ParseError"

    def test_upload_chunk_error_returns_500(self, app_with_overrides, tmp_upload_dir):
        """分块失败返回 500"""
        app, registry = app_with_overrides
        mock_indexer = _make_mock_indexer()
        app.dependency_overrides[get_indexer] = lambda: mock_indexer

        doc_units = [_make_doc_unit()]
        mock_chunker = mock.MagicMock()
        mock_chunker.chunk = mock.MagicMock(side_effect=ChunkError("分块失败"))

        with mock.patch("parser.parse_file", return_value=doc_units), \
             mock.patch("chunker.get_chunker", return_value=mock_chunker):
            client = TestClient(app)
            resp = client.post(
                "/api/files/upload",
                files={"file": ("test.pdf", io.BytesIO(b"content"), "application/pdf")},
            )

        assert resp.status_code == 500
        data = resp.json()
        assert "分块失败" in data["detail"]
        assert data["error_type"] == "ChunkError"

    def test_upload_storage_error_returns_500(self, app_with_overrides, tmp_upload_dir):
        """入库失败返回 500"""
        app, registry = app_with_overrides
        mock_indexer = _make_mock_indexer()
        mock_indexer.index = mock.MagicMock(side_effect=StorageError("入库失败"))
        app.dependency_overrides[get_indexer] = lambda: mock_indexer

        doc_units = [_make_doc_unit()]
        chunks = [_make_chunk()]
        mock_chunker = mock.MagicMock()
        mock_chunker.chunk = mock.MagicMock(return_value=chunks)

        with mock.patch("parser.parse_file", return_value=doc_units), \
             mock.patch("chunker.get_chunker", return_value=mock_chunker):
            client = TestClient(app)
            resp = client.post(
                "/api/files/upload",
                files={"file": ("test.pdf", io.BytesIO(b"content"), "application/pdf")},
            )

        assert resp.status_code == 500
        data = resp.json()
        assert "入库失败" in data["detail"]
        assert data["error_type"] == "StorageError"


# ============================================================
# 知识库管理接口测试
# ============================================================
class TestFileManagement:
    """测试知识库管理接口（列表、详情、删除）"""

    def test_list_files_empty(self, client):
        """空知识库列表"""
        resp = client.get("/api/files")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0
        assert data["files"] == []

    def test_list_files_with_data(self, app_with_overrides):
        """有文件时列表正确"""
        app, registry = app_with_overrides
        # 预填充元数据
        registry.add(FileMeta("f1", "a.pdf", 5, "2024-01-01T00:00:00", "/tmp/a.pdf"))
        registry.add(FileMeta("f2", "b.pdf", 3, "2024-01-02T00:00:00", "/tmp/b.pdf"))

        client = TestClient(app)
        resp = client.get("/api/files")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 2
        # 按上传时间倒序，b.pdf 在前
        assert data["files"][0]["filename"] == "b.pdf"
        assert data["files"][1]["filename"] == "a.pdf"

    def test_get_file_detail_success(self, app_with_overrides):
        """获取文件详情成功"""
        app, registry = app_with_overrides
        registry.add(FileMeta("f1", "test.pdf", 5, "2024-01-01T00:00:00", "/tmp/test.pdf"))

        client = TestClient(app)
        resp = client.get("/api/files/f1")
        assert resp.status_code == 200
        data = resp.json()
        assert data["file_id"] == "f1"
        assert data["filename"] == "test.pdf"
        assert data["chunk_count"] == 5
        assert data["upload_time"] == "2024-01-01T00:00:00"

    def test_get_file_detail_not_found(self, client):
        """文件不存在返回 404"""
        resp = client.get("/api/files/nonexistent")
        assert resp.status_code == 404

    def test_delete_file_success(self, app_with_overrides):
        """删除文件成功"""
        app, registry = app_with_overrides
        registry.add(FileMeta("f1", "test.pdf", 5, "2024-01-01T00:00:00", ""))

        mock_indexer = _make_mock_indexer()
        app.dependency_overrides[get_indexer] = lambda: mock_indexer

        client = TestClient(app)
        resp = client.delete("/api/files/f1")
        assert resp.status_code == 200
        data = resp.json()
        assert data["file_id"] == "f1"
        assert data["status"] == "deleted"
        assert data["chunk_count"] == 5

        # Indexer.delete_file 被调用
        mock_indexer.delete_file.assert_called_once_with("f1")
        # 注册表中已移除
        assert registry.get("f1") is None

    def test_delete_file_not_found(self, client):
        """删除不存在的文件返回 404"""
        resp = client.delete("/api/files/nonexistent")
        assert resp.status_code == 404

    def test_delete_file_storage_error(self, app_with_overrides):
        """删除时存储失败返回 500"""
        app, registry = app_with_overrides
        registry.add(FileMeta("f1", "test.pdf", 5, "2024-01-01T00:00:00", ""))

        mock_indexer = _make_mock_indexer()
        mock_indexer.delete_file = mock.MagicMock(side_effect=StorageError("删除失败"))
        app.dependency_overrides[get_indexer] = lambda: mock_indexer

        client = TestClient(app)
        resp = client.delete("/api/files/f1")
        assert resp.status_code == 500
        data = resp.json()
        assert "删除失败" in data["detail"]


# ============================================================
# 文本问答接口测试
# ============================================================
class TestQAAsk:
    """测试文本问答接口"""

    def test_ask_success(self, app_with_overrides):
        """问答成功：验证流程与返回结构"""
        app, _ = app_with_overrides
        candidates = [_make_candidate("c1", "机器学习内容", score=0.9)]
        app.dependency_overrides[get_query_rewriter] = lambda: _make_mock_rewriter(
            queries=["机器学习", "ML"]
        )
        app.dependency_overrides[get_retrieval_pipeline] = lambda: _make_mock_pipeline(
            candidates=candidates
        )
        app.dependency_overrides[get_generator] = lambda: _make_mock_generator(
            answer="机器学习是AI的分支"
        )

        client = TestClient(app)
        resp = client.post("/api/qa/ask", json={"question": "什么是机器学习"})

        assert resp.status_code == 200
        data = resp.json()
        assert data["answer"] == "机器学习是AI的分支"
        assert len(data["citations"]) >= 1
        assert data["citations"][0]["source"] == "doc.pdf"
        # retrieved_chunks 可选字段存在
        assert data["retrieved_chunks"] is not None
        assert len(data["retrieved_chunks"]) == 1

    def test_ask_empty_question_returns_400(self, client):
        """空问题返回 400"""
        resp = client.post("/api/qa/ask", json={"question": ""})
        # Pydantic min_length=1 校验或路由层校验
        assert resp.status_code in (400, 422)

    def test_ask_retrieve_error_returns_500(self, app_with_overrides):
        """检索失败返回 500"""
        app, _ = app_with_overrides
        app.dependency_overrides[get_query_rewriter] = lambda: _make_mock_rewriter()
        pipeline = _make_mock_pipeline()
        pipeline.retrieve = mock.MagicMock(side_effect=RetrieveError("检索失败"))
        app.dependency_overrides[get_retrieval_pipeline] = lambda: pipeline
        app.dependency_overrides[get_generator] = lambda: _make_mock_generator()

        client = TestClient(app)
        resp = client.post("/api/qa/ask", json={"question": "问题"})

        assert resp.status_code == 500
        data = resp.json()
        assert "检索失败" in data["detail"]
        assert data["error_type"] == "RetrieveError"

    def test_ask_generate_error_returns_500(self, app_with_overrides):
        """生成失败返回 500"""
        app, _ = app_with_overrides
        app.dependency_overrides[get_query_rewriter] = lambda: _make_mock_rewriter()
        app.dependency_overrides[get_retrieval_pipeline] = lambda: _make_mock_pipeline()
        generator = _make_mock_generator()
        generator.generate = mock.MagicMock(side_effect=GenerateError("生成失败"))
        app.dependency_overrides[get_generator] = lambda: generator

        client = TestClient(app)
        resp = client.post("/api/qa/ask", json={"question": "问题"})

        assert resp.status_code == 500
        data = resp.json()
        assert "生成失败" in data["detail"]
        assert data["error_type"] == "GenerateError"

    def test_ask_with_custom_top_k(self, app_with_overrides):
        """自定义 top_k 参数传递给 pipeline"""
        app, _ = app_with_overrides
        pipeline = _make_mock_pipeline()
        app.dependency_overrides[get_query_rewriter] = lambda: _make_mock_rewriter()
        app.dependency_overrides[get_retrieval_pipeline] = lambda: pipeline
        app.dependency_overrides[get_generator] = lambda: _make_mock_generator()

        client = TestClient(app)
        resp = client.post("/api/qa/ask", json={
            "question": "问题",
            "top_k_recall": 20,
            "top_k_rerank": 5,
        })

        assert resp.status_code == 200
        # 验证 top_k 参数被传递
        call_kwargs = pipeline.retrieve.call_args.kwargs
        assert call_kwargs["top_k_recall"] == 20
        assert call_kwargs["top_k_rerank"] == 5


# ============================================================
# 图片提问问答接口测试
# ============================================================
class TestQAAskWithImage:
    """测试图片提问问答接口"""

    def test_ask_with_image_success(self, app_with_overrides):
        """图文问答成功"""
        app, _ = app_with_overrides
        candidates = [_make_candidate("c1", "图片相关文本", score=0.85)]
        rewriter = _make_mock_rewriter(
            image_result={
                "text_queries": ["图片查询", "OCR文本"],
                "image_vector": [0.1] * 768,
            }
        )
        pipeline = _make_mock_pipeline(candidates=candidates)
        generator = _make_mock_generator(answer="根据图片内容回答")
        app.dependency_overrides[get_query_rewriter] = lambda: rewriter
        app.dependency_overrides[get_retrieval_pipeline] = lambda: pipeline
        app.dependency_overrides[get_generator] = lambda: generator

        client = TestClient(app)
        # 上传图片 + 问题
        image_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
        resp = client.post(
            "/api/qa/ask_with_image",
            data={"question": "这张图片是什么"},
            files={"image": ("test.png", io.BytesIO(image_bytes), "image/png")},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["answer"] == "根据图片内容回答"
        assert len(data["citations"]) >= 1
        assert data["retrieved_chunks"] is not None

        # 验证 rewriter.rewrite_with_image 被调用
        rewriter.rewrite_with_image.assert_called_once()
        # 验证 pipeline.retrieve 收到 image_vector
        call_kwargs = pipeline.retrieve.call_args.kwargs
        assert call_kwargs["image_vector"] is not None
        assert len(call_kwargs["image_vector"]) == 768

    def test_ask_with_image_empty_image_returns_400(self, client):
        """空图片返回 400"""
        resp = client.post(
            "/api/qa/ask_with_image",
            data={"question": "问题"},
            files={"image": ("empty.png", io.BytesIO(b""), "image/png")},
        )
        assert resp.status_code == 400

    def test_ask_with_image_retrieve_error_returns_500(self, app_with_overrides):
        """图文问答检索失败返回 500"""
        app, _ = app_with_overrides
        app.dependency_overrides[get_query_rewriter] = lambda: _make_mock_rewriter()
        pipeline = _make_mock_pipeline()
        pipeline.retrieve = mock.MagicMock(side_effect=RetrieveError("图片检索失败"))
        app.dependency_overrides[get_retrieval_pipeline] = lambda: pipeline
        app.dependency_overrides[get_generator] = lambda: _make_mock_generator()

        client = TestClient(app)
        image_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 50
        resp = client.post(
            "/api/qa/ask_with_image",
            data={"question": "问题"},
            files={"image": ("test.png", io.BytesIO(image_bytes), "image/png")},
        )

        assert resp.status_code == 500
        data = resp.json()
        assert "图片检索失败" in data["detail"]
        assert data["error_type"] == "RetrieveError"

    def test_ask_with_image_rewriter_error_returns_500(self, app_with_overrides):
        """图文问答改写失败返回 500"""
        app, _ = app_with_overrides
        rewriter = _make_mock_rewriter()
        rewriter.rewrite_with_image = mock.MagicMock(
            side_effect=RetrieveError("图片向量化失败")
        )
        app.dependency_overrides[get_query_rewriter] = lambda: rewriter
        app.dependency_overrides[get_retrieval_pipeline] = lambda: _make_mock_pipeline()
        app.dependency_overrides[get_generator] = lambda: _make_mock_generator()

        client = TestClient(app)
        image_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 50
        resp = client.post(
            "/api/qa/ask_with_image",
            data={"question": "问题"},
            files={"image": ("test.png", io.BytesIO(image_bytes), "image/png")},
        )

        assert resp.status_code == 500
        data = resp.json()
        assert "图片向量化失败" in data["detail"]


# ============================================================
# 异常处理映射测试
# ============================================================
class TestExceptionMapping:
    """测试 RAGError 子类到 HTTP 状态码的映射"""

    def test_parse_error_maps_to_400(self, app_with_overrides, tmp_upload_dir):
        """ParseError -> 400"""
        app, _ = app_with_overrides
        app.dependency_overrides[get_query_rewriter] = lambda: _make_mock_rewriter()
        pipeline = _make_mock_pipeline()
        # retrieve 内部不会抛 ParseError，这里通过 upload 接口测试
        mock_indexer = _make_mock_indexer()
        app.dependency_overrides[get_indexer] = lambda: mock_indexer

        with mock.patch("parser.parse_file", side_effect=ParseError("解析错误")):
            client = TestClient(app)
            resp = client.post(
                "/api/files/upload",
                files={"file": ("test.pdf", io.BytesIO(b"x"), "application/pdf")},
            )
        assert resp.status_code == 400

    def test_embed_error_maps_to_500(self, app_with_overrides, tmp_upload_dir):
        """EmbedError -> 500"""
        app, _ = app_with_overrides
        mock_indexer = _make_mock_indexer()
        mock_indexer.index = mock.MagicMock(side_effect=EmbedError("向量化失败"))
        app.dependency_overrides[get_indexer] = lambda: mock_indexer

        doc_units = [_make_doc_unit()]
        chunks = [_make_chunk()]
        mock_chunker = mock.MagicMock()
        mock_chunker.chunk = mock.MagicMock(return_value=chunks)

        with mock.patch("parser.parse_file", return_value=doc_units), \
             mock.patch("chunker.get_chunker", return_value=mock_chunker):
            client = TestClient(app)
            resp = client.post(
                "/api/files/upload",
                files={"file": ("test.pdf", io.BytesIO(b"x"), "application/pdf")},
            )
        assert resp.status_code == 500
        assert resp.json()["error_type"] == "EmbedError"


# ============================================================
# 模块导出测试
# ============================================================
class TestModuleExports:
    """测试模块导出"""

    def test_create_app_returns_fastapi(self):
        """create_app 返回 FastAPI 实例"""
        from fastapi import FastAPI
        app = create_app()
        assert isinstance(app, FastAPI)

    def test_api_exports(self):
        """api 模块导出 app 与 create_app"""
        import api
        assert hasattr(api, "app")
        assert hasattr(api, "create_app")

    def test_app_has_routes(self):
        """app 注册了所有路由"""
        app = create_app()
        paths = {route.path for route in app.routes}
        assert "/" in paths
        assert "/health" in paths
        assert "/api/files/upload" in paths
        assert "/api/files" in paths
        assert "/api/qa/ask" in paths
        assert "/api/qa/ask_with_image" in paths
