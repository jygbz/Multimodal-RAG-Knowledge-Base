"""存储层集成测试

覆盖：
  - TextEmbedder / ImageEmbedder（依赖缺失时 skip）
  - ChromaVectorStore：写入 chunk 后可检索回（使用 mock 向量，避免依赖 Embedding 模型）
  - WhooshKeywordStore：写入后 BM25 检索可命中
  - Indexer 编排逻辑（mock embedder）
  - get_vector_store / get_keyword_store 工厂函数
"""
import importlib.util
import os
import shutil
import tempfile
from typing import List
from unittest import mock

import pytest

from chunker.models import Chunk
from utils import EmbedError, StorageError


# ============================================================
# 依赖可用性探测（用于条件 skip）
# ============================================================
def _has_module(name: str) -> bool:
    """探测模块是否可导入"""
    return importlib.util.find_spec(name) is not None


HAS_SENTENCE_TRANSFORMERS = _has_module("sentence_transformers")
HAS_OPEN_CLIP = _has_module("open_clip")
HAS_TORCH = _has_module("torch")
HAS_PIL = _has_module("PIL")
HAS_CHROMADB = _has_module("chromadb")
HAS_WHOOSH = _has_module("whoosh")
HAS_PYMILVUS = _has_module("pymilvus")
HAS_ELASTICSEARCH = _has_module("elasticsearch")


# ============================================================
# 辅助函数
# ============================================================
def _make_text_chunk(
    chunk_id: str,
    text: str,
    file_id: str = "fid1",
    source: str = "test.pdf|/tmp/test.pdf",
    page_num: int = 1,
) -> Chunk:
    """构造纯文本 Chunk"""
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        source=source,
        page_num=page_num,
        file_id=file_id,
    )


def _make_image_chunk(
    chunk_id: str,
    text: str,
    image_binary: bytes = b"\x89PNG\r\n\x1a\n",
    image_index: int = 1,
    file_id: str = "fid1",
    source: str = "test.pdf|/tmp/test.pdf",
    page_num: int = 1,
) -> Chunk:
    """构造图文绑定 Chunk"""
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        source=source,
        page_num=page_num,
        file_id=file_id,
        image_binary=image_binary,
        image_index=image_index,
    )


def _make_mock_vector(dim: int, value: float = 0.1) -> List[float]:
    """构造 mock 向量"""
    return [value] * dim


# ============================================================
# TextEmbedder 测试
# ============================================================
class TestTextEmbedder:
    """测试 TextEmbedder"""

    def test_init_default_values(self):
        """测试默认值初始化"""
        from embedder import TextEmbedder
        te = TextEmbedder()
        assert te.dimension == 1024
        assert te.model_path
        assert te._model is None
        assert te._model_load_attempted is False

    def test_init_custom_values(self):
        """测试自定义参数"""
        from embedder import TextEmbedder
        te = TextEmbedder(model_path="custom/model", dimension=512, normalize_embeddings=False)
        assert te.model_path == "custom/model"
        assert te.dimension == 512
        assert te.normalize_embeddings is False

    def test_embed_empty_text_returns_zero_vector(self):
        """空文本返回零向量"""
        from embedder import TextEmbedder
        te = TextEmbedder(dimension=1024)
        assert te.embed("") == [0.0] * 1024
        assert te.embed("   ") == [0.0] * 1024

    def test_embed_batch_empty_input(self):
        """空输入返回空列表"""
        from embedder import TextEmbedder
        te = TextEmbedder()
        assert te.embed_batch([]) == []

    def test_embed_raises_on_missing_dependency(self):
        """依赖缺失时抛 EmbedError"""
        from embedder import TextEmbedder
        te = TextEmbedder()
        # 强制模型加载失败
        te._model_load_attempted = True
        te._model = None
        with pytest.raises(EmbedError):
            te.embed("test")

    def test_embed_batch_raises_on_missing_dependency(self):
        """批量向量化依赖缺失时抛 EmbedError"""
        from embedder import TextEmbedder
        te = TextEmbedder()
        te._model_load_attempted = True
        te._model = None
        with pytest.raises(EmbedError):
            te.embed_batch(["test"])

    @pytest.mark.skipif(
        not HAS_SENTENCE_TRANSFORMERS,
        reason="sentence-transformers 未安装，跳过实际向量化测试",
    )
    def test_embed_returns_correct_dimension(self):
        """实际向量化返回正确维度（依赖与模型可下载时）"""
        from embedder import TextEmbedder
        te = TextEmbedder()
        # 模型下载属外部依赖，加载失败时 skip 而非 fail
        try:
            vec = te.embed("这是一段测试文本")
        except EmbedError as e:
            pytest.skip(f"文本 Embedding 模型加载失败，跳过实际向量化测试: {e}")
        assert isinstance(vec, list)
        assert len(vec) == te.dimension


# ============================================================
# ImageEmbedder 测试
# ============================================================
class TestImageEmbedder:
    """测试 ImageEmbedder"""

    def test_init_default_values(self):
        """测试默认值初始化"""
        from embedder import ImageEmbedder
        ie = ImageEmbedder()
        assert ie.dimension == 768
        assert ie.model_path
        assert ie._model is None
        assert ie._model_load_attempted is False

    def test_init_custom_values(self):
        """测试自定义参数"""
        from embedder import ImageEmbedder
        ie = ImageEmbedder(model_path="custom/clip", dimension=512)
        assert ie.model_path == "custom/clip"
        assert ie.dimension == 512

    def test_embed_image_empty_returns_zero_vector(self):
        """空图片返回零向量"""
        from embedder import ImageEmbedder
        ie = ImageEmbedder(dimension=768)
        assert ie.embed_image(b"") == [0.0] * 768

    def test_embed_text_empty_returns_zero_vector(self):
        """空文本返回零向量"""
        from embedder import ImageEmbedder
        ie = ImageEmbedder(dimension=768)
        assert ie.embed_text("") == [0.0] * 768
        assert ie.embed_text("   ") == [0.0] * 768

    def test_embed_image_raises_on_missing_dependency(self):
        """图片向量化依赖缺失时抛 EmbedError"""
        from embedder import ImageEmbedder
        ie = ImageEmbedder()
        ie._model_load_attempted = True
        ie._model = None
        with pytest.raises(EmbedError):
            ie.embed_image(b"\x89PNG\r\n\x1a\n")

    def test_embed_text_raises_on_missing_dependency(self):
        """CLIP 文本向量化依赖缺失时抛 EmbedError"""
        from embedder import ImageEmbedder
        ie = ImageEmbedder()
        ie._model_load_attempted = True
        ie._model = None
        with pytest.raises(EmbedError):
            ie.embed_text("test")


# ============================================================
# ChromaVectorStore 测试
# ============================================================
@pytest.mark.skipif(
    not HAS_CHROMADB,
    reason="chromadb 未安装，跳过 ChromaVectorStore 测试",
)
class TestChromaVectorStore:
    """测试 ChromaVectorStore"""

    def setup_method(self):
        """每个测试方法前创建临时持久化目录"""
        self._tmp_dir = tempfile.mkdtemp(prefix="chroma_test_")

    def teardown_method(self):
        """每个测试方法后清理临时目录"""
        if os.path.exists(self._tmp_dir):
            shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def _make_store(self):
        """构造使用临时目录的 ChromaVectorStore"""
        from storage import ChromaVectorStore
        return ChromaVectorStore(persist_dir=self._tmp_dir)

    def test_init_creates_persist_dir(self):
        """初始化时创建持久化目录"""
        from storage import ChromaVectorStore
        new_dir = os.path.join(self._tmp_dir, "subdir")
        store = ChromaVectorStore(persist_dir=new_dir)
        assert os.path.exists(new_dir)
        assert store._persist_dir == new_dir

    def test_add_and_search_text_collection(self):
        """写入文本向量后可检索回"""
        store = self._make_store()
        chunks = [
            _make_text_chunk("c1", "机器学习是人工智能的分支", file_id="f1"),
            _make_text_chunk("c2", "深度学习使用神经网络", file_id="f1"),
        ]
        # 注入 mock 向量，避免依赖 Embedding 模型
        for c in chunks:
            c.text_vector = _make_mock_vector(1024, value=0.2)

        store.add(chunks)

        # 用相同 mock 向量检索，应能命中
        results = store.search(_make_mock_vector(1024, value=0.2), top_k=2, collection="text")
        assert len(results) == 2
        ids = {r["chunk_id"] for r in results}
        assert ids == {"c1", "c2"}
        # 元数据完整
        for r in results:
            assert r["file_id"] == "f1"
            assert r["source"]
            assert r["page_num"] == 1

    def test_add_and_search_image_collection(self):
        """写入图片向量后可在 image collection 检索回"""
        store = self._make_store()
        chunk = _make_image_chunk("c_img1", "图片中的文字", image_index=1, file_id="f1")
        chunk.text_vector = _make_mock_vector(1024, value=0.1)
        chunk.image_vector = _make_mock_vector(768, value=0.3)

        store.add([chunk])

        # 在 image collection 检索
        results = store.search(_make_mock_vector(768, value=0.3), top_k=1, collection="image")
        assert len(results) == 1
        r = results[0]
        assert r["chunk_id"] == "c_img1"
        assert r["file_id"] == "f1"
        assert r["image_index"] == 1

    def test_add_empty_chunks_noop(self):
        """空 chunks 列表写入不报错"""
        store = self._make_store()
        store.add([])
        # 检索应返回空
        results = store.search(_make_mock_vector(1024), top_k=5, collection="text")
        assert results == []

    def test_delete_by_file(self):
        """按 file_id 删除向量"""
        store = self._make_store()
        chunks = [
            _make_text_chunk("c1", "文本1", file_id="f1"),
            _make_text_chunk("c2", "文本2", file_id="f2"),
        ]
        for c in chunks:
            c.text_vector = _make_mock_vector(1024, value=0.5)
        store.add(chunks)

        # 删除 f1
        store.delete_by_file("f1")
        results = store.search(_make_mock_vector(1024, value=0.5), top_k=10, collection="text")
        ids = {r["chunk_id"] for r in results}
        assert ids == {"c2"}

    def test_clear(self):
        """清空 collection"""
        store = self._make_store()
        chunk = _make_text_chunk("c1", "文本1", file_id="f1")
        chunk.text_vector = _make_mock_vector(1024, value=0.5)
        store.add([chunk])

        store.clear()
        results = store.search(_make_mock_vector(1024, value=0.5), top_k=10, collection="text")
        assert results == []


# ============================================================
# WhooshKeywordStore 测试
# ============================================================
@pytest.mark.skipif(
    not HAS_WHOOSH,
    reason="whoosh 未安装，跳过 WhooshKeywordStore 测试",
)
class TestWhooshKeywordStore:
    """测试 WhooshKeywordStore"""

    def setup_method(self):
        """每个测试方法前创建临时索引目录"""
        self._tmp_dir = tempfile.mkdtemp(prefix="whoosh_test_")

    def teardown_method(self):
        """每个测试方法后清理临时目录"""
        if os.path.exists(self._tmp_dir):
            shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def _make_store(self):
        """构造使用临时目录的 WhooshKeywordStore"""
        from storage import WhooshKeywordStore
        return WhooshKeywordStore(index_dir=self._tmp_dir)

    def test_init_creates_index_dir(self):
        """初始化时创建索引目录"""
        from storage import WhooshKeywordStore
        new_dir = os.path.join(self._tmp_dir, "subdir")
        store = WhooshKeywordStore(index_dir=new_dir)
        assert os.path.exists(new_dir)

    def test_add_and_search(self):
        """写入后 BM25 检索可命中"""
        store = self._make_store()
        chunks = [
            _make_text_chunk("c1", "machine learning is a branch of artificial intelligence", file_id="f1"),
            _make_text_chunk("c2", "deep learning uses neural networks", file_id="f1"),
        ]
        store.add(chunks)

        # 英文 BM25 检索（whoosh StemmingAnalyzer 对英文友好）
        results = store.search("machine learning", top_k=2)
        assert len(results) >= 1
        # 第一个结果应包含 "machine learning"
        assert "machine" in results[0]["text"].lower()
        assert results[0]["chunk_id"] in {"c1", "c2"}
        assert results[0]["file_id"] == "f1"

    def test_add_empty_chunks_noop(self):
        """空 chunks 列表写入不报错"""
        store = self._make_store()
        store.add([])
        assert store.search("test", top_k=5) == []

    def test_search_empty_query_returns_empty(self):
        """空查询返回空列表"""
        store = self._make_store()
        store.add([_make_text_chunk("c1", "some text", file_id="f1")])
        assert store.search("", top_k=5) == []
        assert store.search("   ", top_k=5) == []

    def test_delete_by_file(self):
        """按 file_id 删除记录"""
        store = self._make_store()
        chunks = [
            _make_text_chunk("c1", "machine learning text", file_id="f1"),
            _make_text_chunk("c2", "deep learning text", file_id="f2"),
        ]
        store.add(chunks)

        store.delete_by_file("f1")
        results = store.search("learning", top_k=10)
        ids = {r["chunk_id"] for r in results}
        assert ids == {"c2"}

    def test_clear(self):
        """清空索引"""
        store = self._make_store()
        store.add([_make_text_chunk("c1", "machine learning text", file_id="f1")])
        store.clear()
        assert store.search("machine", top_k=5) == []


# ============================================================
# Indexer 编排测试
# ============================================================
class _MockTextEmbedder:
    """mock 文本向量化器"""

    def __init__(self, dim: int = 1024):
        self.dimension = dim
        self.embed_calls = 0
        self.embed_batch_calls = 0

    def embed(self, text: str) -> List[float]:
        self.embed_calls += 1
        return [0.1] * self.dimension

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        self.embed_batch_calls += 1
        return [[0.1] * self.dimension for _ in texts]


class _MockImageEmbedder:
    """mock 图片向量化器"""

    def __init__(self, dim: int = 768):
        self.dimension = dim
        self.embed_image_calls = 0
        self.embed_text_calls = 0

    def embed_image(self, image: bytes) -> List[float]:
        self.embed_image_calls += 1
        return [0.2] * self.dimension

    def embed_text(self, text: str) -> List[float]:
        self.embed_text_calls += 1
        return [0.2] * self.dimension


class _MockVectorStore:
    """mock 向量库"""

    def __init__(self):
        self.add_calls = 0
        self.added_chunks: List[Chunk] = []
        self.delete_calls = 0
        self.deleted_file_ids: List[str] = []
        self.clear_calls = 0

    def add(self, chunks: List[Chunk]) -> None:
        self.add_calls += 1
        self.added_chunks.extend(chunks)

    def search(self, query_vector, top_k=10, collection="text"):
        return []

    def delete_by_file(self, file_id: str) -> None:
        self.delete_calls += 1
        self.deleted_file_ids.append(file_id)

    def clear(self) -> None:
        self.clear_calls += 1


class _MockKeywordStore:
    """mock 关键词库"""

    def __init__(self):
        self.add_calls = 0
        self.added_chunks: List[Chunk] = []
        self.delete_calls = 0
        self.deleted_file_ids: List[str] = []
        self.clear_calls = 0

    def add(self, chunks: List[Chunk]) -> None:
        self.add_calls += 1
        self.added_chunks.extend(chunks)

    def search(self, query: str, top_k=10):
        return []

    def delete_by_file(self, file_id: str) -> None:
        self.delete_calls += 1
        self.deleted_file_ids.append(file_id)

    def clear(self) -> None:
        self.clear_calls += 1


class TestIndexer:
    """测试 Indexer 编排逻辑"""

    def test_index_empty_chunks(self):
        """空 chunks 列表不触发任何调用"""
        from storage import Indexer
        te = _MockTextEmbedder()
        ie = _MockImageEmbedder()
        vs = _MockVectorStore()
        ks = _MockKeywordStore()
        indexer = Indexer(te, ie, vs, ks)

        indexer.index([])
        assert te.embed_batch_calls == 0
        assert ie.embed_image_calls == 0
        assert vs.add_calls == 0
        assert ks.add_calls == 0

    def test_index_text_only_chunks(self):
        """纯文本 chunks：仅文本向量化，无图片向量化"""
        from storage import Indexer
        te = _MockTextEmbedder()
        ie = _MockImageEmbedder()
        vs = _MockVectorStore()
        ks = _MockKeywordStore()
        indexer = Indexer(te, ie, vs, ks)

        chunks = [
            _make_text_chunk("c1", "文本1", file_id="f1"),
            _make_text_chunk("c2", "文本2", file_id="f1"),
        ]
        indexer.index(chunks)

        # 文本向量化被调用
        assert te.embed_batch_calls >= 1
        # 图片向量化未被调用
        assert ie.embed_image_calls == 0
        # 向量库与关键词库各被调用一次
        assert vs.add_calls == 1
        assert ks.add_calls == 1
        # chunks 的 text_vector 已填充
        for c in chunks:
            assert c.text_vector is not None
            assert len(c.text_vector) == 1024
            assert c.image_vector is None
        # 写入向量库与关键词库的 chunks 数量正确
        assert len(vs.added_chunks) == 2
        assert len(ks.added_chunks) == 2

    def test_index_image_chunks(self):
        """含图片的 chunks：文本与图片向量化均被调用"""
        from storage import Indexer
        te = _MockTextEmbedder()
        ie = _MockImageEmbedder()
        vs = _MockVectorStore()
        ks = _MockKeywordStore()
        indexer = Indexer(te, ie, vs, ks)

        chunks = [
            _make_image_chunk("c1", "图文文本", image_index=1, file_id="f1"),
        ]
        indexer.index(chunks)

        # 文本向量化被调用
        assert te.embed_batch_calls >= 1
        # 图片向量化被调用
        assert ie.embed_image_calls == 1
        # chunks 的 text_vector 与 image_vector 已填充
        assert chunks[0].text_vector is not None
        assert chunks[0].image_vector is not None
        assert len(chunks[0].image_vector) == 768

    def test_index_mixed_chunks(self):
        """混合 chunks（纯文本 + 图文）：仅图片 chunk 触发图片向量化"""
        from storage import Indexer
        te = _MockTextEmbedder()
        ie = _MockImageEmbedder()
        vs = _MockVectorStore()
        ks = _MockKeywordStore()
        indexer = Indexer(te, ie, vs, ks)

        chunks = [
            _make_text_chunk("c1", "纯文本", file_id="f1"),
            _make_image_chunk("c2", "图文", image_index=1, file_id="f1"),
            _make_text_chunk("c3", "另一段文本", file_id="f1"),
        ]
        indexer.index(chunks)

        # 仅 1 个图片 chunk
        assert ie.embed_image_calls == 1
        # 所有 chunk 文本向量化
        for c in chunks:
            assert c.text_vector is not None
        # 仅图片 chunk 有 image_vector
        assert chunks[0].image_vector is None
        assert chunks[1].image_vector is not None
        assert chunks[2].image_vector is None

    def test_index_skips_already_vectorized(self):
        """已向量化的 chunk 不重复向量化"""
        from storage import Indexer
        te = _MockTextEmbedder()
        ie = _MockImageEmbedder()
        vs = _MockVectorStore()
        ks = _MockKeywordStore()
        indexer = Indexer(te, ie, vs, ks)

        chunk = _make_text_chunk("c1", "文本", file_id="f1")
        chunk.text_vector = [0.5] * 1024  # 已向量化的向量
        indexer.index([chunk])

        # 文本向量化未被调用（因为已填充）
        assert te.embed_batch_calls == 0
        # 仍写入向量库与关键词库
        assert vs.add_calls == 1
        assert ks.add_calls == 1

    def test_delete_file_calls_both_stores(self):
        """delete_file 同时调用向量库与关键词库的删除"""
        from storage import Indexer
        te = _MockTextEmbedder()
        ie = _MockImageEmbedder()
        vs = _MockVectorStore()
        ks = _MockKeywordStore()
        indexer = Indexer(te, ie, vs, ks)

        indexer.delete_file("f1")
        assert vs.delete_calls == 1
        assert ks.delete_calls == 1
        assert "f1" in vs.deleted_file_ids
        assert "f1" in ks.deleted_file_ids

    def test_delete_file_empty_id_noop(self):
        """空 file_id 不触发删除"""
        from storage import Indexer
        te = _MockTextEmbedder()
        ie = _MockImageEmbedder()
        vs = _MockVectorStore()
        ks = _MockKeywordStore()
        indexer = Indexer(te, ie, vs, ks)

        indexer.delete_file("")
        assert vs.delete_calls == 0
        assert ks.delete_calls == 0

    def test_batch_size_splits_batches(self):
        """batch_size 控制批量向量化分批"""
        from storage import Indexer
        te = _MockTextEmbedder()
        ie = _MockImageEmbedder()
        vs = _MockVectorStore()
        ks = _MockKeywordStore()
        indexer = Indexer(te, ie, vs, ks, batch_size=2)

        chunks = [
            _make_text_chunk(f"c{i}", f"文本{i}", file_id="f1")
            for i in range(5)
        ]
        indexer.index(chunks)

        # 5 个文本，batch_size=2 -> 3 批（2+2+1）
        assert te.embed_batch_calls == 3
        # 所有 chunk 已向量化
        for c in chunks:
            assert c.text_vector is not None


# ============================================================
# 工厂函数测试
# ============================================================
class TestGetVectorStore:
    """测试 get_vector_store 工厂函数"""

    def test_default_returns_chroma(self, monkeypatch):
        """默认配置返回 ChromaVectorStore"""
        from storage import get_vector_store, ChromaVectorStore
        # 使用临时目录避免污染默认 data/chroma_db
        with mock.patch("config.settings.vector_db.type", "chroma"):
            store = get_vector_store()
        assert isinstance(store, ChromaVectorStore)

    def test_unknown_type_raises(self, monkeypatch):
        """未知类型抛 StorageError"""
        from storage import get_vector_store
        with mock.patch("config.settings.vector_db.type", "unknown_db"):
            with pytest.raises(StorageError):
                get_vector_store()


class TestGetKeywordStore:
    """测试 get_keyword_store 工厂函数"""

    def test_default_returns_whoosh(self, monkeypatch):
        """默认配置返回 WhooshKeywordStore"""
        from storage import get_keyword_store, WhooshKeywordStore
        with mock.patch("config.settings.keyword_db.type", "whoosh"):
            store = get_keyword_store()
        assert isinstance(store, WhooshKeywordStore)

    def test_unknown_type_raises(self, monkeypatch):
        """未知类型抛 StorageError"""
        from storage import get_keyword_store
        with mock.patch("config.settings.keyword_db.type", "unknown_db"):
            with pytest.raises(StorageError):
                get_keyword_store()


# ============================================================
# 模块导出测试
# ============================================================
class TestModuleExports:
    """测试模块导出"""

    def test_embedder_exports(self):
        """embedder 模块导出正确"""
        from embedder import TextEmbedder, ImageEmbedder
        assert TextEmbedder is not None
        assert ImageEmbedder is not None

    def test_storage_exports(self):
        """storage 模块导出正确"""
        from storage import (
            BaseVectorStore,
            ChromaVectorStore,
            MilvusVectorStore,
            get_vector_store,
            BaseKeywordStore,
            WhooshKeywordStore,
            ElasticsearchKeywordStore,
            get_keyword_store,
            Indexer,
        )
        assert BaseVectorStore is not None
        assert ChromaVectorStore is not None
        assert MilvusVectorStore is not None
        assert get_vector_store is not None
        assert BaseKeywordStore is not None
        assert WhooshKeywordStore is not None
        assert ElasticsearchKeywordStore is not None
        assert get_keyword_store is not None
        assert Indexer is not None

    def test_all_exports_available(self):
        """__all__ 中的符号均可导入"""
        import storage
        for name in storage.__all__:
            assert hasattr(storage, name), f"storage 缺少导出: {name}"

    def test_embedder_all_exports_available(self):
        """embedder __all__ 中的符号均可导入"""
        import embedder
        for name in embedder.__all__:
            assert hasattr(embedder, name), f"embedder 缺少导出: {name}"


# ============================================================
# 抽象基类测试
# ============================================================
class TestAbstractBaseClasses:
    """测试抽象基类不可直接实例化"""

    def test_base_vector_store_cannot_instantiate(self):
        """BaseVectorStore 不可直接实例化"""
        from storage import BaseVectorStore
        with pytest.raises(TypeError):
            BaseVectorStore()

    def test_base_keyword_store_cannot_instantiate(self):
        """BaseKeywordStore 不可直接实例化"""
        from storage import BaseKeywordStore
        with pytest.raises(TypeError):
            BaseKeywordStore()
