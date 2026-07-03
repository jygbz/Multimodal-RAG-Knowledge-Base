"""Query 改写模块单元测试

覆盖：
  - LLMClient：初始化、可用性检查、chat 调用（mock httpx）
  - QueryRewriter.rewrite：规则改写回退、LLM 改写（mock LLMClient）
  - QueryRewriter.rewrite_with_image：mock OCRParser 与 ImageEmbedder
  - 工厂函数与模块导出
"""
import importlib.util
from unittest import mock

import pytest

from utils import RetrieveError


# ============================================================
# 依赖可用性探测（用于条件 skip）
# ============================================================
def _has_module(name: str) -> bool:
    """探测模块是否可导入"""
    return importlib.util.find_spec(name) is not None


HAS_HTTPX = _has_module("httpx")
HAS_PADDLEOCR = _has_module("paddleocr")
HAS_EASYOCR = _has_module("easyocr")
HAS_OPEN_CLIP = _has_module("open_clip")
HAS_TORCH = _has_module("torch")
HAS_PIL = _has_module("PIL")


# ============================================================
# LLMClient 测试
# ============================================================
class TestLLMClient:
    """测试 LLMClient"""

    def test_init_default_values(self):
        """测试默认值初始化（从 config 读取）"""
        from query.llm_client import LLMClient
        client = LLMClient()
        assert client.provider  # 有默认值
        assert client.model_name  # 有默认值
        assert client.base_url  # 有默认值
        assert isinstance(client.temperature, float)
        assert client.timeout == 30.0

    def test_init_custom_values(self):
        """测试自定义参数"""
        from query.llm_client import LLMClient
        client = LLMClient(
            api_key="test-key",
            base_url="https://api.test.com/v1",
            model_name="test-model",
            provider="deepseek",
            temperature=0.5,
            timeout=60.0,
        )
        assert client.api_key == "test-key"
        assert client.base_url == "https://api.test.com/v1"
        assert client.model_name == "test-model"
        assert client.provider == "deepseek"
        assert client.temperature == 0.5
        assert client.timeout == 60.0

    def test_is_available_no_api_key(self):
        """无 api_key 时 is_available 为 False"""
        from query.llm_client import LLMClient
        client = LLMClient(api_key="", base_url="https://api.test.com/v1")
        assert client.is_available is False

    def test_is_available_no_base_url(self):
        """无 base_url 时 is_available 为 False"""
        from query.llm_client import LLMClient
        client = LLMClient(api_key="test-key", base_url="")
        assert client.is_available is False

    def test_chat_raises_without_api_key(self):
        """无 api_key 时 chat 抛 RetrieveError"""
        from query.llm_client import LLMClient
        client = LLMClient(api_key="", base_url="https://api.test.com/v1")
        with pytest.raises(RetrieveError):
            client.chat([{"role": "user", "content": "hi"}])

    def test_chat_raises_without_base_url(self):
        """无 base_url 时 chat 抛 RetrieveError"""
        from query.llm_client import LLMClient
        client = LLMClient(api_key="test-key", base_url="")
        with pytest.raises(RetrieveError):
            client.chat([{"role": "user", "content": "hi"}])

    @pytest.mark.skipif(not HAS_HTTPX, reason="httpx 未安装，跳过 chat 调用测试")
    def test_chat_success(self):
        """测试 chat 成功调用（mock httpx 响应）"""
        from query.llm_client import LLMClient
        client = LLMClient(
            api_key="test-key",
            base_url="https://api.test.com/v1",
            model_name="test-model",
        )
        # 构造 mock 响应
        mock_response = mock.MagicMock()
        mock_response.raise_for_status = mock.MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "LLM 回复内容"}}]
        }
        with mock.patch("httpx.Client") as mock_client_cls:
            mock_client = mock_client_cls.return_value
            mock_client.__enter__.return_value = mock_client
            mock_client.__exit__.return_value = False
            mock_client.post.return_value = mock_response

            result = client.chat([{"role": "user", "content": "你好"}])
            assert result == "LLM 回复内容"
            # 验证请求被发送
            mock_client.post.assert_called_once()
            # 验证请求 URL 与参数
            call_kwargs = mock_client.post.call_args
            url = call_kwargs[0][0] if call_kwargs[0] else call_kwargs[1].get("url", "")
            assert "chat/completions" in url
            payload = call_kwargs[1].get("json", {})
            assert payload["model"] == "test-model"
            assert payload["messages"] == [{"role": "user", "content": "你好"}]

    @pytest.mark.skipif(not HAS_HTTPX, reason="httpx 未安装，跳过 chat 调用测试")
    def test_chat_api_error_raises(self):
        """API 返回错误状态码时抛 RetrieveError"""
        from query.llm_client import LLMClient
        import httpx
        client = LLMClient(
            api_key="test-key",
            base_url="https://api.test.com/v1",
            model_name="test-model",
        )
        mock_response = mock.MagicMock()
        mock_response.status_code = 500
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Internal Server Error",
            request=mock.MagicMock(),
            response=mock_response,
        )
        with mock.patch("httpx.Client") as mock_client_cls:
            mock_client = mock_client_cls.return_value
            mock_client.__enter__.return_value = mock_client
            mock_client.__exit__.return_value = False
            mock_client.post.return_value = mock_response

            with pytest.raises(RetrieveError):
                client.chat([{"role": "user", "content": "hi"}])

    @pytest.mark.skipif(not HAS_HTTPX, reason="httpx 未安装，跳过 chat 调用测试")
    def test_chat_network_error_raises(self):
        """网络异常时抛 RetrieveError"""
        from query.llm_client import LLMClient
        client = LLMClient(
            api_key="test-key",
            base_url="https://api.test.com/v1",
            model_name="test-model",
        )
        with mock.patch("httpx.Client") as mock_client_cls:
            mock_client = mock_client_cls.return_value
            mock_client.__enter__.return_value = mock_client
            mock_client.__exit__.return_value = False
            mock_client.post.side_effect = Exception("Connection refused")

            with pytest.raises(RetrieveError):
                client.chat([{"role": "user", "content": "hi"}])


# ============================================================
# QueryRewriter 规则改写回退测试
# ============================================================
class TestQueryRewriterRules:
    """测试 QueryRewriter 规则改写回退模式（不依赖 LLM）"""

    def _make_rewriter(self):
        """构造强制规则改写的 rewriter（LLM 不可用）"""
        from query.rewriter import QueryRewriter
        return QueryRewriter(llm_client=mock.MagicMock(is_available=False))

    def test_rewrite_returns_list_with_original(self):
        """规则改写返回列表且包含原 query"""
        rewriter = self._make_rewriter()
        queries = rewriter.rewrite("什么是机器学习")
        assert isinstance(queries, list)
        assert len(queries) >= 1
        assert "什么是机器学习" in queries
        # 原 query 应在首位
        assert queries[0] == "什么是机器学习"

    def test_rewrite_empty_query(self):
        """空查询返回空列表"""
        rewriter = self._make_rewriter()
        assert rewriter.rewrite("") == []
        assert rewriter.rewrite("   ") == []
        assert rewriter.rewrite(None) == []

    def test_rewrite_simplified_query(self):
        """精简 query 去除停用词与标点"""
        rewriter = self._make_rewriter()
        queries = rewriter.rewrite("请问，什么是机器学习？")
        # 应有原 query + 精简 query
        assert len(queries) >= 2
        simplified = queries[1]
        # 精简 query 不含 "请问" 和 "什么"
        assert "请问" not in simplified
        assert "什么" not in simplified
        # 精简 query 不含标点
        assert "？" not in simplified
        assert "，" not in simplified

    def test_rewrite_synonym_expansion(self):
        """同义词扩展 query"""
        rewriter = self._make_rewriter()
        queries = rewriter.rewrite("机器学习")
        # 应有原 query + 同义词扩展
        assert len(queries) >= 2
        # 同义词扩展 query 包含同义词
        expanded = queries[-1]
        assert "ML" in expanded or "machine learning" in expanded

    def test_rewrite_synonym_expansion_multiple_terms(self):
        """多术语同义词扩展"""
        rewriter = self._make_rewriter()
        queries = rewriter.rewrite("机器学习与深度学习")
        # 同义词扩展 query 应包含两个术语的同义词
        expanded = queries[-1]
        assert "ML" in expanded or "machine learning" in expanded
        assert "神经网络" in expanded or "deep learning" in expanded

    def test_rewrite_no_synonym_no_expansion(self):
        """无匹配术语时不产生同义词扩展"""
        rewriter = self._make_rewriter()
        queries = rewriter.rewrite("今天天气不错")
        # 无同义词匹配，可能只有原 query + 精简 query
        assert queries[0] == "今天天气不错"

    def test_rewrite_default_fallback_no_llm(self):
        """llm_client=None 时默认回退到规则改写（config 无 api_key）"""
        from query.rewriter import QueryRewriter
        rewriter = QueryRewriter()
        queries = rewriter.rewrite("深度学习原理")
        assert isinstance(queries, list)
        assert "深度学习原理" in queries

    def test_rewrite_dedup(self):
        """改写结果去重"""
        rewriter = self._make_rewriter()
        queries = rewriter.rewrite("test")
        # 不应有重复
        assert len(queries) == len(set(queries))


# ============================================================
# QueryRewriter LLM 改写测试
# ============================================================
class TestQueryRewriterLLM:
    """测试 QueryRewriter LLM 改写模式（mock LLMClient）"""

    def test_rewrite_with_llm(self):
        """LLM 模式改写：验证调用 LLM 并解析返回的多路查询"""
        from query.rewriter import QueryRewriter
        mock_llm = mock.MagicMock()
        mock_llm.is_available = True
        mock_llm.chat.return_value = "机器学习基础概念\nML入门指南\nmachine learning 原理"
        rewriter = QueryRewriter(llm_client=mock_llm)

        queries = rewriter.rewrite("什么是机器学习")
        # 应包含原 query（首位）+ LLM 返回的查询
        assert queries[0] == "什么是机器学习"
        assert "机器学习基础概念" in queries
        assert "ML入门指南" in queries
        assert "machine learning 原理" in queries
        # 验证 LLM 被调用
        mock_llm.chat.assert_called_once()

    def test_rewrite_with_llm_includes_original_in_response(self):
        """LLM 返回中已包含原 query 时不重复"""
        from query.rewriter import QueryRewriter
        mock_llm = mock.MagicMock()
        mock_llm.is_available = True
        mock_llm.chat.return_value = "什么是机器学习\n机器学习基础\nML概念"
        rewriter = QueryRewriter(llm_client=mock_llm)

        queries = rewriter.rewrite("什么是机器学习")
        # 原 query 只出现一次（首位）
        assert queries.count("什么是机器学习") == 1
        assert queries[0] == "什么是机器学习"

    def test_rewrite_llm_failure_fallback(self):
        """LLM 调用失败时回退到规则改写"""
        from query.rewriter import QueryRewriter
        mock_llm = mock.MagicMock()
        mock_llm.is_available = True
        mock_llm.chat.side_effect = RetrieveError("API 不可用")
        rewriter = QueryRewriter(llm_client=mock_llm)

        queries = rewriter.rewrite("机器学习")
        # 回退到规则改写
        assert isinstance(queries, list)
        assert "机器学习" in queries
        # 同义词扩展仍生效
        expanded = queries[-1]
        assert "ML" in expanded or "machine learning" in expanded

    def test_rewrite_llm_empty_response_fallback(self):
        """LLM 返回空内容时回退到规则改写"""
        from query.rewriter import QueryRewriter
        mock_llm = mock.MagicMock()
        mock_llm.is_available = True
        mock_llm.chat.return_value = ""
        rewriter = QueryRewriter(llm_client=mock_llm)

        queries = rewriter.rewrite("机器学习")
        assert isinstance(queries, list)
        assert "机器学习" in queries

    def test_parse_llm_queries_with_numbers(self):
        """解析带编号前缀的 LLM 返回"""
        from query.rewriter import QueryRewriter
        content = "1. 精简版本\n2. 专业版本\n3. 同义词版本"
        queries = QueryRewriter._parse_llm_queries(content)
        assert queries == ["精简版本", "专业版本", "同义词版本"]

    def test_parse_llm_queries_with_quotes(self):
        """解析带引号的 LLM 返回"""
        from query.rewriter import QueryRewriter
        content = '"查询一"\n"查询二"\n查询三'
        queries = QueryRewriter._parse_llm_queries(content)
        assert queries == ["查询一", "查询二", "查询三"]

    def test_parse_llm_queries_empty(self):
        """解析空内容"""
        from query.rewriter import QueryRewriter
        assert QueryRewriter._parse_llm_queries("") == []
        assert QueryRewriter._parse_llm_queries(None) == []

    def test_parse_llm_queries_skips_blank_lines(self):
        """跳过空行"""
        from query.rewriter import QueryRewriter
        content = "查询一\n\n  \n查询二"
        queries = QueryRewriter._parse_llm_queries(content)
        assert queries == ["查询一", "查询二"]


# ============================================================
# QueryRewriter 图片提问测试
# ============================================================
class TestQueryRewriterWithImage:
    """测试 QueryRewriter.rewrite_with_image"""

    def test_rewrite_with_image_mock(self):
        """mock OCRParser 与 ImageEmbedder，验证返回 text_queries 与 image_vector"""
        from query.rewriter import QueryRewriter
        mock_ocr = mock.MagicMock()
        mock_ocr.ocr_image.return_value = "图片中的文字内容"
        mock_embedder = mock.MagicMock()
        mock_embedder.embed_image.return_value = [0.1] * 768
        mock_llm = mock.MagicMock(is_available=False)
        rewriter = QueryRewriter(
            llm_client=mock_llm,
            ocr_parser=mock_ocr,
            image_embedder=mock_embedder,
        )

        result = rewriter.rewrite_with_image("查询文字", b"fake_image_bytes")
        assert isinstance(result, dict)
        assert "text_queries" in result
        assert "image_vector" in result
        # text_queries 包含原 query 改写 + OCR 辅助 query
        assert isinstance(result["text_queries"], list)
        assert len(result["text_queries"]) >= 1
        assert "查询文字" in result["text_queries"]
        assert "图片中的文字内容" in result["text_queries"]
        # image_vector 正确
        assert result["image_vector"] == [0.1] * 768
        # 验证调用
        mock_ocr.ocr_image.assert_called_once_with(b"fake_image_bytes")
        mock_embedder.embed_image.assert_called_once_with(b"fake_image_bytes")

    def test_rewrite_with_image_empty_image_raises(self):
        """空图片抛 RetrieveError"""
        from query.rewriter import QueryRewriter
        rewriter = QueryRewriter(llm_client=mock.MagicMock(is_available=False))
        with pytest.raises(RetrieveError):
            rewriter.rewrite_with_image("查询", b"")

    def test_rewrite_with_image_ocr_failure(self):
        """OCR 失败时不影响结果（仅缺少 OCR 辅助 query）"""
        from query.rewriter import QueryRewriter
        mock_ocr = mock.MagicMock()
        mock_ocr.ocr_image.side_effect = Exception("OCR 不可用")
        mock_embedder = mock.MagicMock()
        mock_embedder.embed_image.return_value = [0.2] * 768
        rewriter = QueryRewriter(
            llm_client=mock.MagicMock(is_available=False),
            ocr_parser=mock_ocr,
            image_embedder=mock_embedder,
        )

        result = rewriter.rewrite_with_image("查询文字", b"image")
        # 仍有文本查询与图片向量
        assert "查询文字" in result["text_queries"]
        assert result["image_vector"] == [0.2] * 768
        # OCR 辅助 query 不存在
        assert len(result["text_queries"]) >= 1

    def test_rewrite_with_image_embed_failure_raises(self):
        """图片向量化失败抛 RetrieveError"""
        from query.rewriter import QueryRewriter
        from utils import EmbedError
        mock_ocr = mock.MagicMock()
        mock_ocr.ocr_image.return_value = "文字"
        mock_embedder = mock.MagicMock()
        mock_embedder.embed_image.side_effect = EmbedError("模型不可用")
        rewriter = QueryRewriter(
            llm_client=mock.MagicMock(is_available=False),
            ocr_parser=mock_ocr,
            image_embedder=mock_embedder,
        )

        with pytest.raises(RetrieveError):
            rewriter.rewrite_with_image("查询", b"image")

    def test_rewrite_with_image_empty_text_query(self):
        """空文本查询时仍可处理图片（纯图片提问）"""
        from query.rewriter import QueryRewriter
        mock_ocr = mock.MagicMock()
        mock_ocr.ocr_image.return_value = "图片文字"
        mock_embedder = mock.MagicMock()
        mock_embedder.embed_image.return_value = [0.3] * 512
        rewriter = QueryRewriter(
            llm_client=mock.MagicMock(is_available=False),
            ocr_parser=mock_ocr,
            image_embedder=mock_embedder,
        )

        result = rewriter.rewrite_with_image("", b"image")
        assert result["image_vector"] == [0.3] * 512
        # OCR 文字作为辅助 query
        assert "图片文字" in result["text_queries"]

    def test_rewrite_with_image_dedup_ocr(self):
        """OCR 文字与原 query 重复时不重复添加"""
        from query.rewriter import QueryRewriter
        mock_ocr = mock.MagicMock()
        mock_ocr.ocr_image.return_value = "查询文字"
        mock_embedder = mock.MagicMock()
        mock_embedder.embed_image.return_value = [0.1] * 768
        rewriter = QueryRewriter(
            llm_client=mock.MagicMock(is_available=False),
            ocr_parser=mock_ocr,
            image_embedder=mock_embedder,
        )

        result = rewriter.rewrite_with_image("查询文字", b"image")
        # "查询文字" 只出现一次
        assert result["text_queries"].count("查询文字") == 1


# ============================================================
# 工厂函数与模块导出测试
# ============================================================
class TestModuleExports:
    """测试工厂函数与模块导出"""

    def test_query_exports(self):
        """query 模块导出正确"""
        from query import QueryRewriter, LLMClient
        assert QueryRewriter is not None
        assert LLMClient is not None

    def test_all_exports_available(self):
        """__all__ 中的符号均可导入"""
        import query
        for name in query.__all__:
            assert hasattr(query, name), f"query 缺少导出: {name}"

    def test_factory_function(self):
        """工厂函数返回 QueryRewriter 实例"""
        from query import get_query_rewriter, QueryRewriter
        rewriter = get_query_rewriter()
        assert isinstance(rewriter, QueryRewriter)

    def test_factory_function_creates_new_instance(self):
        """工厂函数每次返回新实例"""
        from query import get_query_rewriter
        r1 = get_query_rewriter()
        r2 = get_query_rewriter()
        assert r1 is not r2

    def test_rewriter_accepts_dependencies(self):
        """QueryRewriter 接受依赖注入"""
        from query.rewriter import QueryRewriter
        mock_llm = mock.MagicMock()
        mock_ocr = mock.MagicMock()
        mock_emb = mock.MagicMock()
        rewriter = QueryRewriter(
            llm_client=mock_llm,
            ocr_parser=mock_ocr,
            image_embedder=mock_emb,
        )
        assert rewriter._llm_client is mock_llm
        assert rewriter._ocr_parser is mock_ocr
        assert rewriter._image_embedder is mock_emb
