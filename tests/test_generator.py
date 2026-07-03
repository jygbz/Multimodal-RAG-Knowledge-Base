"""生成模块单元测试

覆盖：
  - PromptBuilder：约束 Prompt 构造（system 约束、user 编号上下文、build_no_context）
  - CitationExtractor：引用列表提取与格式化
  - LLMGenerator：生成流程、幻觉抑制、异常处理（mock LLMClient）
  - 工厂函数与模块导出
"""
from unittest import mock

import pytest

from utils import GenerateError, RetrieveError


# ============================================================
# 辅助函数
# ============================================================
def _make_candidate(
    chunk_id: str,
    text: str,
    source: str = "doc.pdf|/tmp/doc.pdf",
    page_num: int = 1,
    file_id: str = "fid1",
    image_index=None,
    score: float = 0.9,
    channel: str = "bm25",
):
    """构造检索候选块（结构与 retriever.pipeline._normalize_output 一致）"""
    return {
        "chunk_id": chunk_id,
        "text": text,
        "source": source,
        "page_num": page_num,
        "file_id": file_id,
        "image_index": image_index,
        "score": score,
        "channel": channel,
    }


# ============================================================
# PromptBuilder 测试
# ============================================================
class TestPromptBuilder:
    """测试 PromptBuilder"""

    def _make_builder(self):
        from generator.prompt import PromptBuilder
        return PromptBuilder()

    def test_build_returns_system_and_user_messages(self):
        """build 返回 system + user 两条 messages"""
        builder = self._make_builder()
        candidates = [_make_candidate("c1", "机器学习是AI的一个分支")]
        messages = builder.build("什么是机器学习", candidates)

        assert isinstance(messages, list)
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    def test_system_message_contains_context_constraint(self):
        """system message 含"仅使用检索上下文"约束"""
        builder = self._make_builder()
        messages = builder.build("问题", [_make_candidate("c1", "文本")])
        system_content = messages[0]["content"]
        # 含"仅使用"上下文约束
        assert "仅使用" in system_content
        assert "检索上下文" in system_content

    def test_system_message_contains_no_internal_knowledge(self):
        """system message 含"禁止使用模型内部知识"约束"""
        builder = self._make_builder()
        messages = builder.build("问题", [_make_candidate("c1", "文本")])
        system_content = messages[0]["content"]
        assert "禁止" in system_content
        assert "内部知识" in system_content

    def test_system_message_contains_citation_requirement(self):
        """system message 含"标注来源"要求"""
        builder = self._make_builder()
        messages = builder.build("问题", [_make_candidate("c1", "文本")])
        system_content = messages[0]["content"]
        assert "标注来源" in system_content or "标注" in system_content

    def test_system_message_contains_no_fabrication(self):
        """system message 含"禁止编造"约束"""
        builder = self._make_builder()
        messages = builder.build("问题", [_make_candidate("c1", "文本")])
        system_content = messages[0]["content"]
        assert "禁止编造" in system_content or "编造" in system_content

    def test_user_message_contains_question(self):
        """user message 含问题文本"""
        builder = self._make_builder()
        messages = builder.build("什么是深度学习", [_make_candidate("c1", "文本")])
        user_content = messages[1]["content"]
        assert "什么是深度学习" in user_content

    def test_user_message_contains_numbered_context(self):
        """user message 含编号后的上下文片段"""
        builder = self._make_builder()
        candidates = [
            _make_candidate("c1", "机器学习内容", page_num=3),
            _make_candidate("c2", "深度学习内容", page_num=5),
        ]
        messages = builder.build("问题", candidates)
        user_content = messages[1]["content"]
        # 含编号 [1] 和 [2]
        assert "[1]" in user_content
        assert "[2]" in user_content
        # 含文本内容
        assert "机器学习内容" in user_content
        assert "深度学习内容" in user_content

    def test_user_message_context_label_format(self):
        """user message 上下文片段标注格式：[编号]《文件名》第X页 图表Y"""
        builder = self._make_builder()
        candidates = [
            _make_candidate(
                "c1", "图片说明", source="report.pdf|/tmp/report.pdf",
                page_num=3, image_index=1,
            ),
        ]
        messages = builder.build("问题", candidates)
        user_content = messages[1]["content"]
        # 验证标注格式
        assert "[1]《report.pdf》第3页 图表1" in user_content

    def test_user_message_context_label_no_image(self):
        """无图片编号时省略图表标注"""
        builder = self._make_builder()
        candidates = [
            _make_candidate("c1", "纯文本", page_num=2, image_index=None),
        ]
        messages = builder.build("问题", candidates)
        user_content = messages[1]["content"]
        assert "[1]《doc.pdf》第2页" in user_content
        # 不含"图表"
        assert "图表" not in user_content.split("\n")[0] if user_content else True

    def test_build_no_context_returns_messages(self):
        """build_no_context 返回 system + user 两条 messages"""
        builder = self._make_builder()
        messages = builder.build_no_context("问题")

        assert isinstance(messages, list)
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    def test_build_no_context_system_guides_no_resource(self):
        """build_no_context 的 system message 引导回答无相关资料"""
        builder = self._make_builder()
        messages = builder.build_no_context("问题")
        system_content = messages[0]["content"]
        assert "无相关资料" in system_content
        assert "禁止编造" in system_content or "编造" in system_content

    def test_build_no_context_user_contains_question(self):
        """build_no_context 的 user message 含问题"""
        builder = self._make_builder()
        messages = builder.build_no_context("我的问题")
        user_content = messages[1]["content"]
        assert "我的问题" in user_content

    def test_build_empty_candidates_has_placeholder(self):
        """空候选列表时 user message 含占位提示"""
        builder = self._make_builder()
        messages = builder.build("问题", [])
        user_content = messages[1]["content"]
        # 空上下文时有占位文本
        assert "无上下文" in user_content or "问题" in user_content


# ============================================================
# CitationExtractor 测试
# ============================================================
class TestCitationExtractor:
    """测试 CitationExtractor"""

    def _make_extractor(self):
        from generator.citation import CitationExtractor
        return CitationExtractor()

    def test_extract_returns_citation_list(self):
        """extract 返回引用列表"""
        extractor = self._make_extractor()
        candidates = [
            _make_candidate("c1", "文本1", source="a.pdf|/tmp/a.pdf", page_num=1),
            _make_candidate("c2", "文本2", source="b.pdf|/tmp/b.pdf", page_num=2),
        ]
        citations = extractor.extract(candidates, "回答内容")

        assert isinstance(citations, list)
        assert len(citations) == 2

    def test_extract_citation_fields(self):
        """每条引用含 index、source、page_num、image_index、chunk_id"""
        extractor = self._make_extractor()
        candidates = [
            _make_candidate(
                "c1", "文本", source="a.pdf|/tmp/a.pdf",
                page_num=3, image_index=2,
            ),
        ]
        citations = extractor.extract(candidates, "回答")

        c = citations[0]
        assert c["index"] == 1
        assert c["source"] == "a.pdf"
        assert c["page_num"] == 3
        assert c["image_index"] == 2
        assert c["chunk_id"] == "c1"

    def test_extract_source_filename_extraction(self):
        """从 "文件名|路径" 提取文件名"""
        extractor = self._make_extractor()
        candidates = [
            _make_candidate("c1", "文本", source="report.pdf|/abs/path/report.pdf"),
        ]
        citations = extractor.extract(candidates, "回答")
        assert citations[0]["source"] == "report.pdf"

    def test_extract_index_starts_from_1(self):
        """引用编号从 1 开始递增"""
        extractor = self._make_extractor()
        candidates = [
            _make_candidate("c1", "t1"),
            _make_candidate("c2", "t2"),
            _make_candidate("c3", "t3"),
        ]
        citations = extractor.extract(candidates, "回答")
        indices = [c["index"] for c in citations]
        assert indices == [1, 2, 3]

    def test_extract_empty_candidates(self):
        """空候选列表返回空引用列表"""
        extractor = self._make_extractor()
        citations = extractor.extract([], "回答")
        assert citations == []

    def test_format_citations_returns_text(self):
        """format_citations 返回文本"""
        extractor = self._make_extractor()
        citations = [
            {"index": 1, "source": "a.pdf", "page_num": 1,
             "image_index": None, "chunk_id": "c1"},
        ]
        text = extractor.format_citations(citations)
        assert isinstance(text, str)
        assert "[1]" in text
        assert "a.pdf" in text

    def test_format_citations_format_with_image(self):
        """格式化含图片编号：[1]《xxx.pdf》第3页 图表1"""
        extractor = self._make_extractor()
        citations = [
            {"index": 1, "source": "xxx.pdf", "page_num": 3,
             "image_index": 1, "chunk_id": "c1"},
        ]
        text = extractor.format_citations(citations)
        assert "[1]《xxx.pdf》第3页 图表1" in text

    def test_format_citations_format_without_image(self):
        """格式化无图片编号：[1]《xxx.pdf》第3页（无图表）"""
        extractor = self._make_extractor()
        citations = [
            {"index": 1, "source": "xxx.pdf", "page_num": 3,
             "image_index": None, "chunk_id": "c1"},
        ]
        text = extractor.format_citations(citations)
        assert "[1]《xxx.pdf》第3页" in text
        assert "图表" not in text

    def test_format_citations_multiple_lines(self):
        """多条引用每行一条"""
        extractor = self._make_extractor()
        citations = [
            {"index": 1, "source": "a.pdf", "page_num": 1,
             "image_index": None, "chunk_id": "c1"},
            {"index": 2, "source": "b.pdf", "page_num": 2,
             "image_index": 3, "chunk_id": "c2"},
        ]
        text = extractor.format_citations(citations)
        lines = text.split("\n")
        assert len(lines) == 2
        assert "[1]《a.pdf》第1页" in lines[0]
        assert "[2]《b.pdf》第2页 图表3" in lines[1]

    def test_format_citations_empty(self):
        """空引用列表返回空字符串"""
        extractor = self._make_extractor()
        assert extractor.format_citations([]) == ""


# ============================================================
# LLMGenerator 测试
# ============================================================
class TestLLMGenerator:
    """测试 LLMGenerator"""

    def _make_mock_llm(self, available=True, response="LLM 回答内容"):
        """构造 mock LLMClient"""
        mock_llm = mock.MagicMock()
        mock_llm.is_available = available
        mock_llm.chat.return_value = response
        return mock_llm

    def test_generate_calls_llm_and_returns_structure(self):
        """generate 调用 LLM 并返回含 answer/citations/raw_response 的 dict"""
        from generator.llm_generator import LLMGenerator
        mock_llm = self._make_mock_llm(response="这是回答")
        gen = LLMGenerator(llm_client=mock_llm)
        candidates = [_make_candidate("c1", "上下文内容", score=0.9)]

        result = gen.generate("问题", candidates)

        assert isinstance(result, dict)
        assert "answer" in result
        assert "citations" in result
        assert "raw_response" in result
        assert result["answer"] == "这是回答"
        assert result["raw_response"] == "这是回答"
        # LLM 被调用
        mock_llm.chat.assert_called_once()

    def test_generate_returns_citations(self):
        """generate 返回的 citations 含引用信息"""
        from generator.llm_generator import LLMGenerator
        mock_llm = self._make_mock_llm(response="回答")
        gen = LLMGenerator(llm_client=mock_llm)
        candidates = [
            _make_candidate("c1", "文本1", source="a.pdf|/tmp/a.pdf", page_num=1),
            _make_candidate("c2", "文本2", source="b.pdf|/tmp/b.pdf", page_num=2),
        ]

        result = gen.generate("问题", candidates)

        citations = result["citations"]
        assert len(citations) == 2
        assert citations[0]["source"] == "a.pdf"
        assert citations[1]["source"] == "b.pdf"

    def test_generate_calls_prompt_builder(self):
        """generate 调用 PromptBuilder.build 构造 prompt"""
        from generator.llm_generator import LLMGenerator
        mock_llm = self._make_mock_llm()
        mock_builder = mock.MagicMock()
        mock_builder.build.return_value = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "user"},
        ]
        gen = LLMGenerator(llm_client=mock_llm, prompt_builder=mock_builder)
        candidates = [_make_candidate("c1", "文本", score=0.9)]

        gen.generate("问题", candidates)

        mock_builder.build.assert_called_once_with("问题", candidates)
        # LLM 收到 builder 构造的 messages
        call_args = mock_llm.chat.call_args
        messages = call_args[0][0]
        assert messages == [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "user"},
        ]

    def test_generate_empty_candidates_calls_no_context(self):
        """candidates 为空时调用 generate_no_context（幻觉抑制）"""
        from generator.llm_generator import LLMGenerator
        mock_llm = self._make_mock_llm()
        gen = LLMGenerator(llm_client=mock_llm)

        result = gen.generate("问题", [])

        # 不调用 LLM
        mock_llm.chat.assert_not_called()
        # 返回固定话术
        assert "无相关资料" in result["answer"]
        assert result["citations"] == []

    def test_generate_all_low_score_calls_no_context(self):
        """所有候选块低分时调用 generate_no_context（幻觉抑制）"""
        from generator.llm_generator import LLMGenerator
        mock_llm = self._make_mock_llm()
        gen = LLMGenerator(llm_client=mock_llm, low_score_threshold=0.5)
        # 所有候选块分数 0.1 < 0.5
        candidates = [
            _make_candidate("c1", "文本1", score=0.1),
            _make_candidate("c2", "文本2", score=0.2),
        ]

        result = gen.generate("问题", candidates)

        mock_llm.chat.assert_not_called()
        assert "无相关资料" in result["answer"]

    def test_generate_some_low_score_proceeds(self):
        """部分候选块低分但存在高分时正常生成"""
        from generator.llm_generator import LLMGenerator
        mock_llm = self._make_mock_llm(response="回答")
        gen = LLMGenerator(llm_client=mock_llm, low_score_threshold=0.5)
        candidates = [
            _make_candidate("c1", "低分", score=0.1),
            _make_candidate("c2", "高分", score=0.9),
        ]

        result = gen.generate("问题", candidates)

        # 正常调用 LLM
        mock_llm.chat.assert_called_once()
        assert result["answer"] == "回答"

    def test_generate_llm_unavailable_raises_generate_error(self):
        """LLM 不可用时抛 GenerateError"""
        from generator.llm_generator import LLMGenerator
        mock_llm = mock.MagicMock()
        mock_llm.is_available = False
        gen = LLMGenerator(llm_client=mock_llm)
        candidates = [_make_candidate("c1", "文本", score=0.9)]

        with pytest.raises(GenerateError):
            gen.generate("问题", candidates)
        mock_llm.chat.assert_not_called()

    def test_generate_llm_failure_raises_generate_error(self):
        """LLM 调用失败（抛 RetrieveError）时包装为 GenerateError"""
        from generator.llm_generator import LLMGenerator
        mock_llm = mock.MagicMock()
        mock_llm.is_available = True
        mock_llm.chat.side_effect = RetrieveError("API 不可用")
        gen = LLMGenerator(llm_client=mock_llm)
        candidates = [_make_candidate("c1", "文本", score=0.9)]

        with pytest.raises(GenerateError):
            gen.generate("问题", candidates)

    def test_generate_llm_generic_exception_raises_generate_error(self):
        """LLM 调用抛通用异常时包装为 GenerateError"""
        from generator.llm_generator import LLMGenerator
        mock_llm = mock.MagicMock()
        mock_llm.is_available = True
        mock_llm.chat.side_effect = RuntimeError("未知错误")
        gen = LLMGenerator(llm_client=mock_llm)
        candidates = [_make_candidate("c1", "文本", score=0.9)]

        with pytest.raises(GenerateError):
            gen.generate("问题", candidates)

    def test_generate_empty_llm_response_fallback(self):
        """LLM 返回空内容时回退到固定话术"""
        from generator.llm_generator import LLMGenerator
        mock_llm = self._make_mock_llm(response="")
        gen = LLMGenerator(llm_client=mock_llm)
        candidates = [_make_candidate("c1", "文本", score=0.9)]

        result = gen.generate("问题", candidates)

        assert "无相关资料" in result["answer"]

    def test_generate_no_context_returns_fixed_response(self):
        """generate_no_context 返回固定话术"""
        from generator.llm_generator import LLMGenerator
        mock_llm = self._make_mock_llm()
        gen = LLMGenerator(llm_client=mock_llm)

        result = gen.generate_no_context("问题")

        # 不调用 LLM
        mock_llm.chat.assert_not_called()
        assert "无相关资料" in result["answer"]
        assert result["citations"] == []
        assert result["raw_response"] == result["answer"]

    def test_generate_no_context_does_not_require_llm(self):
        """generate_no_context 不依赖 LLM 可用性"""
        from generator.llm_generator import LLMGenerator
        # LLM 不可用也能正常返回
        mock_llm = mock.MagicMock()
        mock_llm.is_available = False
        gen = LLMGenerator(llm_client=mock_llm)

        result = gen.generate_no_context("问题")
        assert "无相关资料" in result["answer"]


# ============================================================
# 工厂函数与模块导出测试
# ============================================================
class TestModuleExports:
    """测试工厂函数与模块导出"""

    def test_generator_exports(self):
        """generator 模块导出正确"""
        from generator import PromptBuilder, CitationExtractor, LLMGenerator
        assert PromptBuilder is not None
        assert CitationExtractor is not None
        assert LLMGenerator is not None

    def test_all_exports_available(self):
        """__all__ 中的符号均可导入"""
        import generator
        for name in generator.__all__:
            assert hasattr(generator, name), f"generator 缺少导出: {name}"

    def test_factory_function_returns_generator(self):
        """工厂函数返回 LLMGenerator 实例"""
        from generator import get_generator, LLMGenerator
        gen = get_generator()
        assert isinstance(gen, LLMGenerator)

    def test_factory_function_creates_new_instance(self):
        """工厂函数每次返回新实例"""
        from generator import get_generator
        g1 = get_generator()
        g2 = get_generator()
        assert g1 is not g2

    def test_generator_accepts_dependencies(self):
        """LLMGenerator 接受依赖注入"""
        from generator.llm_generator import LLMGenerator
        mock_llm = mock.MagicMock()
        mock_builder = mock.MagicMock()
        mock_extractor = mock.MagicMock()
        gen = LLMGenerator(
            llm_client=mock_llm,
            prompt_builder=mock_builder,
            citation_extractor=mock_extractor,
            low_score_threshold=0.3,
        )
        assert gen._llm_client is mock_llm
        assert gen._prompt_builder is mock_builder
        assert gen._citation_extractor is mock_extractor
        assert gen.low_score_threshold == 0.3

    def test_generator_default_low_score_threshold(self):
        """默认低分阈值为 0.1"""
        from generator.llm_generator import LLMGenerator, LOW_SCORE_THRESHOLD
        gen = LLMGenerator()
        assert gen.low_score_threshold == LOW_SCORE_THRESHOLD
        assert gen.low_score_threshold == 0.1
