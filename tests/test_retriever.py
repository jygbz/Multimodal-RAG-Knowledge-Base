"""检索流水线集成测试

覆盖：
  - BM25Channel / TextVectorChannel / ImageVectorChannel（mock store/embedder，
    验证调用与返回结构）
  - ResultMerger 合并去重（构造重复 chunk_id，验证去重与分数合并）
  - Reranker（依赖缺失时验证回退逻辑；mock 模型验证过滤与排序）
  - RetrievalPipeline 端到端编排（mock 各组件，验证三路召回→合并→rerank 流程）
  - 工厂函数与模块导出
"""
import importlib.util
from typing import List
from unittest import mock

import pytest

from utils import RetrieveError


# ============================================================
# 依赖可用性探测（用于条件 skip）
# ============================================================
def _has_module(name: str) -> bool:
    """探测模块是否可导入"""
    return importlib.util.find_spec(name) is not None


HAS_FLAG_EMBEDDING = _has_module("FlagEmbedding")


# ============================================================
# 辅助函数
# ============================================================
def _make_hit(
    chunk_id: str,
    text: str,
    score: float = 1.0,
    source: str = "test.pdf|/tmp/test.pdf",
    page_num: int = 1,
    file_id: str = "fid1",
    image_index=None,
):
    """构造 store.search 返回的单条 hit"""
    return {
        "chunk_id": chunk_id,
        "text": text,
        "score": score,
        "source": source,
        "page_num": page_num,
        "file_id": file_id,
        "image_index": image_index,
    }


# ============================================================
# BM25Channel 测试
# ============================================================
class TestBM25Channel:
    """测试 BM25Channel"""

    def test_search_returns_unified_structure(self):
        """search 返回统一结构且 channel="bm25" """
        from retriever.channels import BM25Channel
        mock_store = mock.MagicMock()
        mock_store.search.return_value = [
            _make_hit("c1", "机器学习", score=2.5),
            _make_hit("c2", "深度学习", score=1.8),
        ]
        channel = BM25Channel(keyword_store=mock_store)

        results = channel.search("机器学习", top_k=50)

        # 验证调用了 keyword_store.search
        mock_store.search.assert_called_once_with("机器学习", top_k=50)
        assert len(results) == 2
        for r in results:
            assert r["channel"] == "bm25"
            assert "chunk_id" in r
            assert "text" in r
            assert "score" in r
            assert "source" in r
            assert "page_num" in r
            assert "file_id" in r
            assert "image_index" in r
        assert results[0]["chunk_id"] == "c1"
        assert results[0]["score"] == 2.5

    def test_search_empty_query_returns_empty(self):
        """空查询返回空列表"""
        from retriever.channels import BM25Channel
        mock_store = mock.MagicMock()
        channel = BM25Channel(keyword_store=mock_store)

        assert channel.search("", top_k=10) == []
        assert channel.search("   ", top_k=10) == []
        # 空查询不调用 store
        mock_store.search.assert_not_called()

    def test_search_store_failure_raises_retrieve_error(self):
        """store 检索异常包装为 RetrieveError"""
        from retriever.channels import BM25Channel
        mock_store = mock.MagicMock()
        mock_store.search.side_effect = Exception("whoosh 不可用")
        channel = BM25Channel(keyword_store=mock_store)

        with pytest.raises(RetrieveError):
            channel.search("query", top_k=10)

    def test_search_passes_retrieve_error_through(self):
        """store 抛 RetrieveError 时原样向上抛"""
        from retriever.channels import BM25Channel
        mock_store = mock.MagicMock()
        mock_store.search.side_effect = RetrieveError("store 错误")
        channel = BM25Channel(keyword_store=mock_store)

        with pytest.raises(RetrieveError):
            channel.search("query", top_k=10)


# ============================================================
# TextVectorChannel 测试
# ============================================================
class TestTextVectorChannel:
    """测试 TextVectorChannel"""

    def test_search_embeds_query_then_searches_text_collection(self):
        """先 embed query，再在 text collection 检索"""
        from retriever.channels import TextVectorChannel
        mock_embedder = mock.MagicMock()
        mock_embedder.embed.return_value = [0.1] * 1024
        mock_store = mock.MagicMock()
        mock_store.search.return_value = [
            _make_hit("c1", "向量检索文本", score=0.9),
        ]
        channel = TextVectorChannel(
            text_embedder=mock_embedder, vector_store=mock_store,
        )

        results = channel.search("查询", top_k=30)

        # 验证 embed 被调用
        mock_embedder.embed.assert_called_once_with("查询")
        # 验证 vector_store.search 在 text collection 检索
        mock_store.search.assert_called_once()
        call_args = mock_store.search.call_args
        assert call_args[0][0] == [0.1] * 1024  # query_vector
        assert call_args[1]["top_k"] == 30
        assert call_args[1]["collection"] == "text"
        # 返回结构
        assert len(results) == 1
        assert results[0]["channel"] == "text_vector"
        assert results[0]["chunk_id"] == "c1"
        assert results[0]["score"] == 0.9

    def test_search_empty_query_returns_empty(self):
        """空查询返回空列表，不调用 embedder"""
        from retriever.channels import TextVectorChannel
        mock_embedder = mock.MagicMock()
        mock_store = mock.MagicMock()
        channel = TextVectorChannel(
            text_embedder=mock_embedder, vector_store=mock_store,
        )

        assert channel.search("", top_k=10) == []
        mock_embedder.embed.assert_not_called()
        mock_store.search.assert_not_called()

    def test_search_embed_failure_raises_retrieve_error(self):
        """embed 失败包装为 RetrieveError"""
        from retriever.channels import TextVectorChannel
        mock_embedder = mock.MagicMock()
        mock_embedder.embed.side_effect = Exception("模型不可用")
        mock_store = mock.MagicMock()
        channel = TextVectorChannel(
            text_embedder=mock_embedder, vector_store=mock_store,
        )

        with pytest.raises(RetrieveError):
            channel.search("query", top_k=10)
        # embed 失败不应继续调用 store
        mock_store.search.assert_not_called()

    def test_search_store_failure_raises_retrieve_error(self):
        """vector_store 检索失败包装为 RetrieveError"""
        from retriever.channels import TextVectorChannel
        mock_embedder = mock.MagicMock()
        mock_embedder.embed.return_value = [0.1] * 1024
        mock_store = mock.MagicMock()
        mock_store.search.side_effect = Exception("chromadb 错误")
        channel = TextVectorChannel(
            text_embedder=mock_embedder, vector_store=mock_store,
        )

        with pytest.raises(RetrieveError):
            channel.search("query", top_k=10)


# ============================================================
# ImageVectorChannel 测试
# ============================================================
class TestImageVectorChannel:
    """测试 ImageVectorChannel"""

    def test_search_uses_image_collection(self):
        """在 image collection 检索"""
        from retriever.channels import ImageVectorChannel
        mock_store = mock.MagicMock()
        mock_store.search.return_value = [
            _make_hit("c_img1", "图片对应文本", score=0.85, image_index=1),
        ]
        channel = ImageVectorChannel(vector_store=mock_store)
        query_vec = [0.2] * 768

        results = channel.search(query_vec, top_k=20)

        mock_store.search.assert_called_once_with(
            query_vec, top_k=20, collection="image",
        )
        assert len(results) == 1
        assert results[0]["channel"] == "image_vector"
        assert results[0]["chunk_id"] == "c_img1"
        assert results[0]["image_index"] == 1
        assert results[0]["score"] == 0.85

    def test_search_empty_vector_returns_empty(self):
        """空向量返回空列表"""
        from retriever.channels import ImageVectorChannel
        mock_store = mock.MagicMock()
        channel = ImageVectorChannel(vector_store=mock_store)

        assert channel.search([], top_k=10) == []
        assert channel.search(None, top_k=10) == []
        mock_store.search.assert_not_called()

    def test_search_store_failure_raises_retrieve_error(self):
        """store 检索失败包装为 RetrieveError"""
        from retriever.channels import ImageVectorChannel
        mock_store = mock.MagicMock()
        mock_store.search.side_effect = Exception("image collection 错误")
        channel = ImageVectorChannel(vector_store=mock_store)

        with pytest.raises(RetrieveError):
            channel.search([0.1] * 768, top_k=10)


# ============================================================
# ResultMerger 测试
# ============================================================
class TestResultMerger:
    """测试 ResultMerger 合并去重"""

    def test_merge_dedup_by_chunk_id(self):
        """相同 chunk_id 去重"""
        from retriever.merger import ResultMerger
        merger = ResultMerger()

        bm25_results = [
            {"chunk_id": "c1", "text": "文本1", "score": 2.0, "channel": "bm25"},
            {"chunk_id": "c2", "text": "文本2", "score": 1.0, "channel": "bm25"},
        ]
        vector_results = [
            {"chunk_id": "c1", "text": "文本1", "score": 0.8, "channel": "text_vector"},
            {"chunk_id": "c3", "text": "文本3", "score": 0.5, "channel": "text_vector"},
        ]

        merged = merger.merge([bm25_results, vector_results], top_k=50)

        # 去重后 c1, c2, c3 共 3 条
        ids = {m["chunk_id"] for m in merged}
        assert ids == {"c1", "c2", "c3"}

    def test_merge_combines_channels(self):
        """去重时累积来源 channel"""
        from retriever.merger import ResultMerger
        merger = ResultMerger()

        bm25_results = [
            {"chunk_id": "c1", "text": "文本1", "score": 2.0, "channel": "bm25"},
        ]
        vector_results = [
            {"chunk_id": "c1", "text": "文本1", "score": 0.8, "channel": "text_vector"},
        ]
        image_results = [
            {"chunk_id": "c1", "text": "文本1", "score": 0.6, "channel": "image_vector"},
        ]

        merged = merger.merge([bm25_results, vector_results, image_results])

        assert len(merged) == 1
        # channels 列表含三路
        assert set(merged[0]["channels"]) == {"bm25", "text_vector", "image_vector"}
        # channel 字段为 "+" 连接
        assert "bm25" in merged[0]["channel"]
        assert "text_vector" in merged[0]["channel"]
        assert "image_vector" in merged[0]["channel"]

    def test_merge_takes_max_normalized_score(self):
        """分数归一化后取最大值"""
        from retriever.merger import ResultMerger
        merger = ResultMerger()

        # bm25 路：max=2.0，c1 归一化=1.0，c2 归一化=0.5
        bm25_results = [
            {"chunk_id": "c1", "text": "t1", "score": 2.0, "channel": "bm25"},
            {"chunk_id": "c2", "text": "t2", "score": 1.0, "channel": "bm25"},
        ]
        # vector 路：max=0.8，c1 归一化=1.0，c2 归一化=0.625
        vector_results = [
            {"chunk_id": "c1", "text": "t1", "score": 0.8, "channel": "text_vector"},
            {"chunk_id": "c2", "text": "t2", "score": 0.5, "channel": "text_vector"},
        ]

        merged = merger.merge([bm25_results, vector_results])
        by_id = {m["chunk_id"]: m for m in merged}

        # c1 两路归一化均为 1.0，取最大 = 1.0
        assert by_id["c1"]["score"] == 1.0
        # c2 bm25 归一化=0.5，vector 归一化=0.625，取最大 = 0.625
        assert by_id["c2"]["score"] == pytest.approx(0.625)

    def test_merge_sorted_desc_by_score(self):
        """结果按分数降序排序"""
        from retriever.merger import ResultMerger
        merger = ResultMerger()

        results_a = [
            {"chunk_id": "c1", "text": "t1", "score": 1.0, "channel": "bm25"},
            {"chunk_id": "c2", "text": "t2", "score": 0.5, "channel": "bm25"},
            {"chunk_id": "c3", "text": "t3", "score": 0.8, "channel": "bm25"},
        ]

        merged = merger.merge([results_a], top_k=50)
        scores = [m["score"] for m in merged]
        assert scores == sorted(scores, reverse=True)

    def test_merge_respects_top_k(self):
        """top_k 限制返回数量"""
        from retriever.merger import ResultMerger
        merger = ResultMerger()

        results = [
            {"chunk_id": f"c{i}", "text": f"t{i}", "score": float(i), "channel": "bm25"}
            for i in range(10)
        ]
        merged = merger.merge([results], top_k=3)
        assert len(merged) == 3
        # 取分数最高的 3 条
        assert merged[0]["score"] == 1.0  # 归一化后最高为 1.0

    def test_merge_empty_inputs(self):
        """空输入返回空列表"""
        from retriever.merger import ResultMerger
        merger = ResultMerger()

        assert merger.merge([], top_k=50) == []
        assert merger.merge([[], []], top_k=50) == []

    def test_merge_skips_missing_chunk_id(self):
        """缺少 chunk_id 的候选项被跳过"""
        from retriever.merger import ResultMerger
        merger = ResultMerger()

        results = [
            {"chunk_id": "c1", "text": "t1", "score": 1.0, "channel": "bm25"},
            {"chunk_id": None, "text": "t2", "score": 1.0, "channel": "bm25"},
        ]
        merged = merger.merge([results], top_k=50)
        assert len(merged) == 1
        assert merged[0]["chunk_id"] == "c1"


# ============================================================
# Reranker 测试
# ============================================================
class TestReranker:
    """测试 Reranker"""

    def test_init_default_values(self):
        """默认值初始化"""
        from retriever.reranker import Reranker
        reranker = Reranker()
        assert reranker.model_path
        assert reranker.score_threshold == 0.1
        assert reranker.use_fp16 is True
        assert reranker._model is None
        assert reranker._model_load_attempted is False

    def test_init_custom_values(self):
        """自定义参数"""
        from retriever.reranker import Reranker
        reranker = Reranker(
            model_path="custom/reranker",
            score_threshold=0.3,
            use_fp16=False,
        )
        assert reranker.model_path == "custom/reranker"
        assert reranker.score_threshold == 0.3
        assert reranker.use_fp16 is False

    def test_rerank_empty_candidates_returns_empty(self):
        """空候选返回空列表"""
        from retriever.reranker import Reranker
        reranker = Reranker()
        assert reranker.rerank("query", [], top_k=10) == []

    def test_rerank_fallback_when_dependency_missing(self):
        """FlagEmbedding 缺失时回退到按原分数排序"""
        from retriever.reranker import Reranker
        reranker = Reranker()
        # 强制进入回退模式（模拟依赖缺失）
        reranker._model_load_attempted = True
        reranker._model = None
        reranker._fallback_mode = True

        candidates = [
            {"chunk_id": "c1", "text": "t1", "score": 0.3, "channel": "bm25"},
            {"chunk_id": "c2", "text": "t2", "score": 0.9, "channel": "text_vector"},
            {"chunk_id": "c3", "text": "t3", "score": 0.5, "channel": "image_vector"},
        ]
        result = reranker.rerank("query", candidates, top_k=10)

        # 按原分数降序
        assert len(result) == 3
        assert result[0]["chunk_id"] == "c2"
        assert result[1]["chunk_id"] == "c3"
        assert result[2]["chunk_id"] == "c1"

    def test_rerank_fallback_respects_top_k(self):
        """回退模式 top_k 限制返回数量"""
        from retriever.reranker import Reranker
        reranker = Reranker()
        reranker._model_load_attempted = True
        reranker._model = None
        reranker._fallback_mode = True

        candidates = [
            {"chunk_id": f"c{i}", "text": f"t{i}", "score": float(i) / 10, "channel": "bm25"}
            for i in range(5)
        ]
        result = reranker.rerank("query", candidates, top_k=2)
        assert len(result) == 2
        # 最高分在前
        assert result[0]["score"] >= result[1]["score"]

    def test_rerank_empty_query_falls_back(self):
        """空 query 回退到按原分数排序"""
        from retriever.reranker import Reranker
        reranker = Reranker()
        reranker._model_load_attempted = True
        reranker._model = None
        reranker._fallback_mode = True

        candidates = [
            {"chunk_id": "c1", "text": "t1", "score": 0.1, "channel": "bm25"},
            {"chunk_id": "c2", "text": "t2", "score": 0.9, "channel": "text_vector"},
        ]
        result = reranker.rerank("", candidates, top_k=10)
        assert result[0]["chunk_id"] == "c2"

    def test_rerank_with_mock_model_filters_low_score(self):
        """mock 模型：低分过滤与排序"""
        from retriever.reranker import Reranker

        class _MockModel:
            def __init__(self, scores):
                self.scores = scores
                self.calls = 0

            def compute_score(self, pairs, normalize=True):
                self.calls += 1
                return self.scores

        reranker = Reranker(score_threshold=0.1)
        # 注入 mock 模型
        mock_model = _MockModel([0.9, 0.05, 0.5])
        reranker._model = mock_model
        reranker._model_load_attempted = True
        reranker._fallback_mode = False

        candidates = [
            {"chunk_id": "c1", "text": "t1", "score": 0.3, "channel": "bm25"},
            {"chunk_id": "c2", "text": "t2", "score": 0.2, "channel": "text_vector"},
            {"chunk_id": "c3", "text": "t3", "score": 0.1, "channel": "image_vector"},
        ]
        result = reranker.rerank("query", candidates, top_k=10)

        # c2 得分 0.05 < 0.1 被过滤
        ids = [r["chunk_id"] for r in result]
        assert "c2" not in ids
        assert set(ids) == {"c1", "c3"}
        # 按重排分数降序：c1(0.9) > c3(0.5)
        assert result[0]["chunk_id"] == "c1"
        assert result[1]["chunk_id"] == "c3"
        # score 已更新为重排分数
        assert result[0]["score"] == 0.9
        assert result[0]["rerank_score"] == 0.9
        # 模型被调用
        assert mock_model.calls == 1

    def test_rerank_with_mock_model_respects_top_k(self):
        """mock 模型：top_k 限制"""
        from retriever.reranker import Reranker

        class _MockModel:
            def __init__(self, scores):
                self.scores = scores

            def compute_score(self, pairs, normalize=True):
                return self.scores

        reranker = Reranker(score_threshold=0.0)
        reranker._model = _MockModel([0.9, 0.8, 0.7])
        reranker._model_load_attempted = True
        reranker._fallback_mode = False

        candidates = [
            {"chunk_id": "c1", "text": "t1", "score": 0.3, "channel": "bm25"},
            {"chunk_id": "c2", "text": "t2", "score": 0.2, "channel": "text_vector"},
            {"chunk_id": "c3", "text": "t3", "score": 0.1, "channel": "image_vector"},
        ]
        result = reranker.rerank("query", candidates, top_k=2)
        assert len(result) == 2

    def test_rerank_skips_empty_text_candidates(self):
        """无文本的候选被跳过"""
        from retriever.reranker import Reranker

        class _MockModel:
            def __init__(self):
                self.calls = 0

            def compute_score(self, pairs, normalize=True):
                self.calls += 1
                return [0.9] * len(pairs)

        reranker = Reranker(score_threshold=0.0)
        mock_model = _MockModel()
        reranker._model = mock_model
        reranker._model_load_attempted = True
        reranker._fallback_mode = False

        candidates = [
            {"chunk_id": "c1", "text": "有文本", "score": 0.3, "channel": "bm25"},
            {"chunk_id": "c2", "text": "", "score": 0.2, "channel": "text_vector"},
            {"chunk_id": "c3", "text": "   ", "score": 0.1, "channel": "image_vector"},
        ]
        result = reranker.rerank("query", candidates, top_k=10)
        # 仅 c1 有有效文本
        ids = [r["chunk_id"] for r in result]
        assert ids == ["c1"]

    def test_rerank_compute_score_failure_falls_back(self):
        """compute_score 异常时回退"""
        from retriever.reranker import Reranker

        class _MockModel:
            def compute_score(self, pairs, normalize=True):
                raise RuntimeError("推理失败")

        reranker = Reranker()
        reranker._model = _MockModel()
        reranker._model_load_attempted = True
        reranker._fallback_mode = False

        candidates = [
            {"chunk_id": "c1", "text": "t1", "score": 0.3, "channel": "bm25"},
            {"chunk_id": "c2", "text": "t2", "score": 0.9, "channel": "text_vector"},
        ]
        result = reranker.rerank("query", candidates, top_k=10)
        # 回退按原分数排序
        assert result[0]["chunk_id"] == "c2"
        assert result[1]["chunk_id"] == "c1"

    def test_rerank_single_candidate_returns_float_score(self):
        """单候选 compute_score 返回 float 时正确处理"""
        from retriever.reranker import Reranker

        class _MockModel:
            def compute_score(self, pairs, normalize=True):
                # 单对返回 float 而非 list
                return 0.85

        reranker = Reranker(score_threshold=0.0)
        reranker._model = _MockModel()
        reranker._model_load_attempted = True
        reranker._fallback_mode = False

        candidates = [
            {"chunk_id": "c1", "text": "t1", "score": 0.3, "channel": "bm25"},
        ]
        result = reranker.rerank("query", candidates, top_k=10)
        assert len(result) == 1
        assert result[0]["score"] == 0.85

    @pytest.mark.skipif(
        not HAS_FLAG_EMBEDDING,
        reason="FlagEmbedding 未安装，跳过真实模型加载测试",
    )
    def test_rerank_real_model_load(self):
        """真实模型加载（依赖与模型可下载时）"""
        from retriever.reranker import Reranker
        reranker = Reranker()
        # _ensure_model 内部捕获异常并回退，不抛出；模型不可下载时 _model 为 None
        reranker._ensure_model()
        if reranker._model is None:
            pytest.skip("Rerank 模型加载失败（可能网络不可达），跳过")
        assert reranker._model is not None


# ============================================================
# RetrievalPipeline 测试
# ============================================================
class TestRetrievalPipeline:
    """测试 RetrievalPipeline 端到端编排"""

    def _make_mock_components(self):
        """构造 mock 的各组件"""
        bm25 = mock.MagicMock()
        text_vec = mock.MagicMock()
        image_vec = mock.MagicMock()
        merger = mock.MagicMock()
        reranker = mock.MagicMock()
        return bm25, text_vec, image_vec, merger, reranker

    def test_retrieve_text_only_flow(self):
        """纯文本查询：三路召回→合并→rerank 完整流程"""
        from retriever.pipeline import RetrievalPipeline
        bm25, text_vec, image_vec, merger, reranker = self._make_mock_components()

        # 各通道返回结果
        bm25.search.return_value = [
            {"chunk_id": "c1", "text": "t1", "score": 2.0, "channel": "bm25"},
        ]
        text_vec.search.return_value = [
            {"chunk_id": "c2", "text": "t2", "score": 0.9, "channel": "text_vector"},
        ]
        # 合并器返回合并后的候选
        merger.merge.return_value = [
            {"chunk_id": "c1", "text": "t1", "score": 1.0, "channel": "bm25"},
            {"chunk_id": "c2", "text": "t2", "score": 0.9, "channel": "text_vector"},
        ]
        # reranker 返回重排结果
        reranker.rerank.return_value = [
            {"chunk_id": "c2", "text": "t2", "score": 0.95, "channel": "text_vector",
             "source": "s.pdf", "page_num": 1, "image_index": None},
            {"chunk_id": "c1", "text": "t1", "score": 0.8, "channel": "bm25",
             "source": "s.pdf", "page_num": 2, "image_index": None},
        ]

        pipeline = RetrievalPipeline(bm25, text_vec, image_vec, merger, reranker)
        result = pipeline.retrieve(
            text_queries=["机器学习"], top_k_recall=50, top_k_rerank=10,
        )

        # 验证 BM25 与文本向量通道被调用
        bm25.search.assert_called_once()
        text_vec.search.assert_called_once()
        # 无 image_vector，图像通道未被调用
        image_vec.search.assert_not_called()
        # 合并器被调用
        merger.merge.assert_called_once()
        # reranker 用首条 query 重排
        reranker.rerank.assert_called_once()
        rerank_args = reranker.rerank.call_args
        assert rerank_args[0][0] == "机器学习"  # primary_query
        # 返回结构统一
        assert len(result) == 2
        for r in result:
            assert "chunk_id" in r
            assert "text" in r
            assert "source" in r
            assert "page_num" in r
            assert "image_index" in r
            assert "score" in r
            assert "channel" in r
        assert result[0]["chunk_id"] == "c2"

    def test_retrieve_with_image_vector(self):
        """含 image_vector：三路均被调用"""
        from retriever.pipeline import RetrievalPipeline
        bm25, text_vec, image_vec, merger, reranker = self._make_mock_components()

        bm25.search.return_value = []
        text_vec.search.return_value = []
        image_vec.search.return_value = [
            {"chunk_id": "c_img", "text": "图片文本", "score": 0.7, "channel": "image_vector"},
        ]
        merger.merge.return_value = [
            {"chunk_id": "c_img", "text": "图片文本", "score": 1.0, "channel": "image_vector"},
        ]
        reranker.rerank.return_value = [
            {"chunk_id": "c_img", "text": "图片文本", "score": 0.88, "channel": "image_vector",
             "source": "s.pdf", "page_num": 1, "image_index": 0},
        ]

        pipeline = RetrievalPipeline(bm25, text_vec, image_vec, merger, reranker)
        result = pipeline.retrieve(
            text_queries=["查询"],
            image_vector=[0.1] * 768,
            top_k_recall=50,
            top_k_rerank=10,
        )

        # 三路均被调用
        bm25.search.assert_called_once()
        text_vec.search.assert_called_once()
        image_vec.search.assert_called_once()
        # image 通道收到向量参数
        image_call_args = image_vec.search.call_args
        assert image_call_args[0][0] == [0.1] * 768
        assert len(result) == 1
        assert result[0]["chunk_id"] == "c_img"

    def test_retrieve_image_only_no_text_queries(self):
        """仅图片向量（无文本查询）：仅图像通道被调用"""
        from retriever.pipeline import RetrievalPipeline
        bm25, text_vec, image_vec, merger, reranker = self._make_mock_components()

        image_vec.search.return_value = [
            {"chunk_id": "c1", "text": "t1", "score": 0.9, "channel": "image_vector"},
        ]
        merger.merge.return_value = [
            {"chunk_id": "c1", "text": "t1", "score": 1.0, "channel": "image_vector"},
        ]
        reranker.rerank.return_value = [
            {"chunk_id": "c1", "text": "t1", "score": 0.9, "channel": "image_vector",
             "source": "s.pdf", "page_num": 1, "image_index": 0},
        ]

        pipeline = RetrievalPipeline(bm25, text_vec, image_vec, merger, reranker)
        result = pipeline.retrieve(
            text_queries=[],
            image_vector=[0.2] * 768,
            top_k_recall=50,
            top_k_rerank=10,
        )

        bm25.search.assert_not_called()
        text_vec.search.assert_not_called()
        image_vec.search.assert_called_once()
        # 空 query 时 reranker 仍被调用（内部回退）
        reranker.rerank.assert_called_once()
        assert reranker.rerank.call_args[0][0] == ""
        assert len(result) == 1

    def test_retrieve_empty_inputs_raises(self):
        """text_queries 与 image_vector 同时为空抛 RetrieveError"""
        from retriever.pipeline import RetrievalPipeline
        bm25, text_vec, image_vec, merger, reranker = self._make_mock_components()
        pipeline = RetrievalPipeline(bm25, text_vec, image_vec, merger, reranker)

        with pytest.raises(RetrieveError):
            pipeline.retrieve(text_queries=[], image_vector=None)

    def test_retrieve_no_candidates_returns_empty(self):
        """合并后无候选返回空列表"""
        from retriever.pipeline import RetrievalPipeline
        bm25, text_vec, image_vec, merger, reranker = self._make_mock_components()
        bm25.search.return_value = []
        text_vec.search.return_value = []
        merger.merge.return_value = []

        pipeline = RetrievalPipeline(bm25, text_vec, image_vec, merger, reranker)
        result = pipeline.retrieve(text_queries=["q"], top_k_recall=50, top_k_rerank=10)

        assert result == []
        # 无候选时不调用 reranker
        reranker.rerank.assert_not_called()

    def test_retrieve_multiple_text_queries(self):
        """多路文本查询：每条 query 都触发 BM25 + 文本向量检索"""
        from retriever.pipeline import RetrievalPipeline
        bm25, text_vec, image_vec, merger, reranker = self._make_mock_components()
        bm25.search.return_value = []
        text_vec.search.return_value = []
        merger.merge.return_value = []
        reranker.rerank.return_value = []

        pipeline = RetrievalPipeline(bm25, text_vec, image_vec, merger, reranker)
        pipeline.retrieve(
            text_queries=["q1", "q2", "q3"], top_k_recall=50, top_k_rerank=10,
        )

        # 3 条 query 各触发一次 BM25 + 文本向量
        assert bm25.search.call_count == 3
        assert text_vec.search.call_count == 3

    def test_retrieve_channel_failure_does_not_break_pipeline(self):
        """单通道失败不影响其他通道"""
        from retriever.pipeline import RetrievalPipeline
        bm25, text_vec, image_vec, merger, reranker = self._make_mock_components()
        # BM25 通道抛异常
        bm25.search.side_effect = RetrieveError("BM25 不可用")
        text_vec.search.return_value = [
            {"chunk_id": "c1", "text": "t1", "score": 0.9, "channel": "text_vector"},
        ]
        merger.merge.return_value = [
            {"chunk_id": "c1", "text": "t1", "score": 1.0, "channel": "text_vector"},
        ]
        reranker.rerank.return_value = [
            {"chunk_id": "c1", "text": "t1", "score": 0.9, "channel": "text_vector",
             "source": "s.pdf", "page_num": 1, "image_index": None},
        ]

        pipeline = RetrievalPipeline(bm25, text_vec, image_vec, merger, reranker)
        result = pipeline.retrieve(text_queries=["q"], top_k_recall=50, top_k_rerank=10)

        # BM25 失败但流程继续，返回文本向量通道结果
        assert len(result) == 1
        assert result[0]["chunk_id"] == "c1"

    def test_retrieve_merger_failure_raises(self):
        """合并器异常抛 RetrieveError"""
        from retriever.pipeline import RetrievalPipeline
        bm25, text_vec, image_vec, merger, reranker = self._make_mock_components()
        bm25.search.return_value = []
        text_vec.search.return_value = []
        merger.merge.side_effect = Exception("合并失败")

        pipeline = RetrievalPipeline(bm25, text_vec, image_vec, merger, reranker)
        with pytest.raises(RetrieveError):
            pipeline.retrieve(text_queries=["q"])

    def test_retrieve_reranker_failure_raises(self):
        """reranker 异常抛 RetrieveError"""
        from retriever.pipeline import RetrievalPipeline
        bm25, text_vec, image_vec, merger, reranker = self._make_mock_components()
        bm25.search.return_value = []
        text_vec.search.return_value = []
        merger.merge.return_value = [
            {"chunk_id": "c1", "text": "t1", "score": 1.0, "channel": "bm25"},
        ]
        reranker.rerank.side_effect = Exception("rerank 失败")

        pipeline = RetrievalPipeline(bm25, text_vec, image_vec, merger, reranker)
        with pytest.raises(RetrieveError):
            pipeline.retrieve(text_queries=["q"])

    def test_retrieve_passes_top_k_to_channels(self):
        """top_k_recall 传递给各通道，top_k_rerank 传递给 reranker"""
        from retriever.pipeline import RetrievalPipeline
        bm25, text_vec, image_vec, merger, reranker = self._make_mock_components()
        bm25.search.return_value = []
        text_vec.search.return_value = []
        # 提供非空候选，确保流程走到 reranker
        merger.merge.return_value = [
            {"chunk_id": "c1", "text": "t1", "score": 1.0, "channel": "bm25"},
        ]
        reranker.rerank.return_value = [
            {"chunk_id": "c1", "text": "t1", "score": 0.9, "channel": "bm25",
             "source": "s.pdf", "page_num": 1, "image_index": None},
        ]

        pipeline = RetrievalPipeline(bm25, text_vec, image_vec, merger, reranker)
        pipeline.retrieve(
            text_queries=["q"], top_k_recall=30, top_k_rerank=5,
        )

        bm25_call = bm25.search.call_args
        assert bm25_call[0][1] == 30 or bm25_call[1].get("top_k") == 30
        text_vec_call = text_vec.search.call_args
        assert text_vec_call[0][1] == 30 or text_vec_call[1].get("top_k") == 30
        # merger top_k
        merger_call = merger.merge.call_args
        assert merger_call[1].get("top_k") == 30
        # reranker top_k
        reranker_call = reranker.rerank.call_args
        assert reranker_call[1].get("top_k") == 5


# ============================================================
# 工厂函数与模块导出测试
# ============================================================
class TestModuleExports:
    """测试工厂函数与模块导出"""

    def test_retriever_exports(self):
        """retriever 模块导出正确"""
        from retriever import (
            BM25Channel,
            TextVectorChannel,
            ImageVectorChannel,
            ResultMerger,
            Reranker,
            RetrievalPipeline,
            get_retrieval_pipeline,
        )
        assert BM25Channel is not None
        assert TextVectorChannel is not None
        assert ImageVectorChannel is not None
        assert ResultMerger is not None
        assert Reranker is not None
        assert RetrievalPipeline is not None
        assert get_retrieval_pipeline is not None

    def test_all_exports_available(self):
        """__all__ 中的符号均可导入"""
        import retriever
        for name in retriever.__all__:
            assert hasattr(retriever, name), f"retriever 缺少导出: {name}"

    def test_factory_function_returns_pipeline(self):
        """工厂函数返回 RetrievalPipeline 实例"""
        from retriever import get_retrieval_pipeline, RetrievalPipeline
        pipeline = get_retrieval_pipeline()
        assert isinstance(pipeline, RetrievalPipeline)
        # 各组件已注入
        assert pipeline.bm25_channel is not None
        assert pipeline.text_vector_channel is not None
        assert pipeline.image_vector_channel is not None
        assert pipeline.merger is not None
        assert pipeline.reranker is not None

    def test_factory_function_creates_new_instance(self):
        """工厂函数每次返回新实例"""
        from retriever import get_retrieval_pipeline
        p1 = get_retrieval_pipeline()
        p2 = get_retrieval_pipeline()
        assert p1 is not p2

    def test_pipeline_accepts_dependency_injection(self):
        """RetrievalPipeline 接受依赖注入"""
        from retriever.pipeline import RetrievalPipeline
        bm25 = mock.MagicMock()
        text_vec = mock.MagicMock()
        image_vec = mock.MagicMock()
        merger = mock.MagicMock()
        reranker = mock.MagicMock()

        pipeline = RetrievalPipeline(
            bm25_channel=bm25,
            text_vector_channel=text_vec,
            image_vector_channel=image_vec,
            merger=merger,
            reranker=reranker,
            max_workers=5,
        )
        assert pipeline.bm25_channel is bm25
        assert pipeline.text_vector_channel is text_vec
        assert pipeline.image_vector_channel is image_vec
        assert pipeline.merger is merger
        assert pipeline.reranker is reranker
        assert pipeline.max_workers == 5
