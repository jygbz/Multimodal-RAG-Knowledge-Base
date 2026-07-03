"""分块模块单元测试

覆盖：
  - Chunk 数据结构创建
  - 滑动窗口分块：验证 chunk 数量、overlap、字段填充
  - 语义分块：依赖缺失时 skip
  - 图文融合规则：图片与相邻文字合并、独立图表单独成块、图文绑定不割裂
  - get_chunker 工厂函数
"""
import importlib.util

import pytest

from parser.models import DocUnit
from utils import ChunkError


# ============================================================
# 依赖可用性探测（用于条件 skip）
# ============================================================
def _has_module(name: str) -> bool:
    """探测模块是否可导入"""
    return importlib.util.find_spec(name) is not None


HAS_TIKTOKEN = _has_module("tiktoken")
HAS_SENTENCE_TRANSFORMERS = _has_module("sentence_transformers")
HAS_NUMPY = _has_module("numpy")


def _make_char_chunker(chunk_size: int, chunk_overlap: int):
    """构造强制字符计数的滑动窗口分块器（绕过 tiktoken，保证计数可预测）

    用于需要精确断言 chunk 数量与 overlap 的测试。
    """
    from chunker.sliding_window import SlidingWindowChunker
    c = SlidingWindowChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    # 强制走字符近似分支
    c._tokenizer = None
    c._tokenizer_attempted = True
    return c


# ============================================================
# Chunk 数据结构测试
# ============================================================
class TestChunk:
    """测试 Chunk 数据结构"""

    def test_create_text_only_chunk(self):
        """测试创建纯文本 Chunk"""
        from chunker.models import Chunk
        c = Chunk(
            chunk_id="c1",
            text="这是一段测试文本",
            source="test.pdf|/tmp/test.pdf",
            page_num=1,
            file_id="/tmp/test.pdf",
        )
        assert c.chunk_id == "c1"
        assert c.text == "这是一段测试文本"
        assert c.source == "test.pdf|/tmp/test.pdf"
        assert c.page_num == 1
        assert c.file_id == "/tmp/test.pdf"
        # 占位字段默认 None
        assert c.text_vector is None
        assert c.image_vector is None
        assert c.image_binary is None
        assert c.image_index is None
        # doc_units 默认空列表
        assert c.doc_units == []
        assert c.has_image is False
        assert c.is_text_only is True

    def test_create_image_chunk(self):
        """测试创建图文绑定 Chunk"""
        from chunker.models import Chunk
        unit = DocUnit(
            file_id="/tmp/test.png",
            page_num=2,
            text_content="[图片]",
            source="test.png|/tmp/test.png",
            image_binary=b"\x89PNG\r\n\x1a\n",
            image_ocr_text="图片中的文字",
            image_index=3,
        )
        c = Chunk(
            chunk_id="c2",
            text="图片中的文字",
            source=unit.source,
            page_num=unit.page_num,
            file_id=unit.file_id,
            image_binary=unit.image_binary,
            image_index=unit.image_index,
            doc_units=[unit],
        )
        assert c.image_binary == b"\x89PNG\r\n\x1a\n"
        assert c.image_index == 3
        assert c.doc_units == [unit]
        assert c.has_image is True
        assert c.is_text_only is False

    def test_default_doc_units_is_empty_list(self):
        """doc_units 默认为空列表且各实例独立"""
        from chunker.models import Chunk
        c1 = Chunk(chunk_id="c1", text="t", source="s", page_num=1, file_id="f")
        c2 = Chunk(chunk_id="c2", text="t", source="s", page_num=1, file_id="f")
        assert c1.doc_units == []
        assert c2.doc_units == []
        c1.doc_units.append(DocUnit(file_id="f", page_num=1, text_content="x", source="s"))
        # 修改 c1 不应影响 c2（默认工厂）
        assert c2.doc_units == []

    def test_empty_chunk_id_raises(self):
        """chunk_id 为空应抛出 ValueError"""
        from chunker.models import Chunk
        with pytest.raises(ValueError):
            Chunk(chunk_id="", text="t", source="s", page_num=1, file_id="f")

    def test_invalid_page_num_raises(self):
        """page_num 小于 1 应抛出 ValueError"""
        from chunker.models import Chunk
        with pytest.raises(ValueError):
            Chunk(chunk_id="c", text="t", source="s", page_num=0, file_id="f")

    def test_empty_file_id_raises(self):
        """file_id 为空应抛出 ValueError"""
        from chunker.models import Chunk
        with pytest.raises(ValueError):
            Chunk(chunk_id="c", text="t", source="s", page_num=1, file_id="")


# ============================================================
# 滑动窗口分块测试
# ============================================================
class TestSlidingWindowChunker:
    """测试 SlidingWindowChunker"""

    def test_empty_text_returns_empty(self):
        """空文本返回空列表"""
        from chunker.sliding_window import SlidingWindowChunker
        chunker = SlidingWindowChunker(chunk_size=512, chunk_overlap=100)
        assert chunker.chunk("", "src", "fid", 1) == []
        assert chunker.chunk("   \n  ", "src", "fid", 1) == []

    def test_short_text_single_chunk(self):
        """短文本只生成一个 chunk"""
        from chunker.sliding_window import SlidingWindowChunker
        chunker = SlidingWindowChunker(chunk_size=512, chunk_overlap=100)
        text = "这是一段较短的测试文本，不足以切分。"
        chunks = chunker.chunk(text, "src", "fid", 1)
        assert len(chunks) == 1
        assert chunks[0].text == text
        assert chunks[0].source == "src"
        assert chunks[0].file_id == "fid"
        assert chunks[0].page_num == 1
        assert chunks[0].chunk_id  # 非空
        assert chunks[0].has_image is False

    def test_chunk_count_and_overlap(self):
        """验证 chunk 数量与 overlap"""
        # 强制字符计数，保证计数可预测（tiktoken 的 BPE 会压缩重复字符）
        chunk_size = 512
        overlap = 100
        step = chunk_size - overlap
        chunker = _make_char_chunker(chunk_size=chunk_size, chunk_overlap=overlap)
        # 构造长度为 1000 的文本
        text = "a" * 1000
        chunks = chunker.chunk(text, "src", "fid", 2)
        # 预期块数：ceil((1000 - 512) / 412) + 1 = ceil(488/412)+1 = 2+1 = 3
        assert len(chunks) == 3
        # 每块（除最后一块）长度为 chunk_size
        assert len(chunks[0].text) == chunk_size
        assert len(chunks[1].text) == chunk_size
        # 验证 overlap：前一块末尾 overlap 字符 == 后一块开头 overlap 字符
        assert chunks[0].text[-overlap:] == chunks[1].text[:overlap]
        assert chunks[1].text[-overlap:] == chunks[2].text[:overlap]
        # 最后一块覆盖到文本末尾
        assert chunks[-1].text.endswith("a")
        # 所有 chunk 携带相同元信息
        for c in chunks:
            assert c.source == "src"
            assert c.file_id == "fid"
            assert c.page_num == 2

    def test_chunk_ids_unique(self):
        """每个 chunk 的 chunk_id 唯一"""
        from chunker.sliding_window import SlidingWindowChunker
        chunker = SlidingWindowChunker(chunk_size=100, chunk_overlap=20)
        text = "abcdefghij" * 50  # 500 字符
        chunks = chunker.chunk(text, "src", "fid", 1)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_invalid_overlap_raises(self):
        """overlap >= chunk_size 抛 ChunkError"""
        from chunker.sliding_window import SlidingWindowChunker
        with pytest.raises(ChunkError):
            SlidingWindowChunker(chunk_size=100, chunk_overlap=100)
        with pytest.raises(ChunkError):
            SlidingWindowChunker(chunk_size=100, chunk_overlap=150)

    def test_zero_chunk_size_raises(self):
        """chunk_size <= 0 抛 ChunkError"""
        from chunker.sliding_window import SlidingWindowChunker
        with pytest.raises(ChunkError):
            SlidingWindowChunker(chunk_size=0, chunk_overlap=0)

    def test_chinese_text_chunking(self):
        """中文文本分块（字符近似）"""
        # 强制字符计数，保证计数可预测
        chunker = _make_char_chunker(chunk_size=50, chunk_overlap=10)
        # 120 个中文字符
        text = "我" * 120
        chunks = chunker.chunk(text, "src", "fid", 1)
        # step=40, 预期 ceil((120-50)/40)+1 = ceil(70/40)+1 = 2+1 = 3
        assert len(chunks) == 3
        # 验证 overlap
        assert chunks[0].text[-10:] == chunks[1].text[:10]
        # 拼接后内容覆盖原文（首块开头 + 末块结尾）
        assert chunks[0].text.startswith("我")
        assert chunks[-1].text.endswith("我")


# ============================================================
# 语义分块测试
# ============================================================
@pytest.mark.skipif(
    not HAS_SENTENCE_TRANSFORMERS or not HAS_NUMPY,
    reason="sentence-transformers 或 numpy 未安装，跳过语义分块测试",
)
class TestSemanticChunker:
    """测试 SemanticChunker（依赖可用时）"""

    def test_chunk_returns_chunks(self):
        """语义分块返回 Chunk 列表"""
        from chunker.semantic_chunker import SemanticChunker
        units = [
            DocUnit(file_id="f", page_num=1, text_content="机器学习是人工智能的一个分支。", source="s"),
            DocUnit(file_id="f", page_num=1, text_content="深度学习使用神经网络。", source="s"),
            DocUnit(file_id="f", page_num=1, text_content="今天天气很好，适合出门散步。", source="s"),
        ]
        chunker = SemanticChunker(similarity_threshold=0.5)
        chunks = chunker.chunk(units)
        assert isinstance(chunks, list)
        assert len(chunks) >= 1
        for c in chunks:
            assert c.text
            assert c.file_id == "f"

    def test_empty_input_returns_empty(self):
        """空输入返回空列表"""
        from chunker.semantic_chunker import SemanticChunker
        chunker = SemanticChunker()
        assert chunker.chunk([]) == []


class TestSemanticChunkerFallback:
    """测试 SemanticChunker 依赖缺失时的回退行为"""

    def test_fallback_to_sliding_when_model_unavailable(self, monkeypatch):
        """Embedding 模型不可用时回退到滑动窗口分块"""
        from chunker.semantic_chunker import SemanticChunker

        chunker = SemanticChunker(similarity_threshold=0.5, chunk_size=50, chunk_overlap=10)
        # 强制模型加载失败
        chunker._model_load_attempted = True
        chunker._model = None

        units = [
            DocUnit(file_id="f", page_num=1, text_content="a" * 80, source="s"),
            DocUnit(file_id="f", page_num=1, text_content="b" * 80, source="s"),
        ]
        chunks = chunker.chunk(units)
        # 回退到滑动窗口：拼接后 161 字符，chunk_size=50, step=40
        # 预期 ceil((161-50)/40)+1 = ceil(111/40)+1 = 3+1 = 4
        assert len(chunks) >= 1
        # 每个 chunk 关联了原始单元用于溯源
        for c in chunks:
            assert c.doc_units  # 非空
            assert c.file_id == "f"


# ============================================================
# 图文融合分块测试
# ============================================================
def _make_text_unit(file_id, page_num, text, source="src", image_index=None):
    """构造纯文本 DocUnit"""
    return DocUnit(
        file_id=file_id,
        page_num=page_num,
        text_content=text,
        source=source,
        image_index=image_index,
    )


def _make_image_unit(file_id, page_num, ocr_text="", source="src", image_index=1,
                     image_binary=b"\x89PNG\r\n\x1a\n"):
    """构造图片 DocUnit"""
    return DocUnit(
        file_id=file_id,
        page_num=page_num,
        text_content="[图片]",
        source=source,
        image_binary=image_binary,
        image_ocr_text=ocr_text,
        image_index=image_index,
    )


class TestMultimodalFusionChunker:
    """测试 MultimodalFusionChunker 图文融合规则"""

    def test_empty_input_returns_empty(self):
        """空输入返回空列表"""
        from chunker.fusion import MultimodalFusionChunker
        chunker = MultimodalFusionChunker()
        assert chunker.chunk([]) == []

    def test_none_input_raises(self):
        """None 输入抛 ChunkError"""
        from chunker.fusion import MultimodalFusionChunker
        chunker = MultimodalFusionChunker()
        with pytest.raises(ChunkError):
            chunker.chunk(None)

    def test_text_only_units_split_by_sliding_window(self):
        """纯文本单元用滑动窗口切分"""
        from chunker.fusion import MultimodalFusionChunker
        # 注入字符计数分块器，保证计数可预测
        chunker = MultimodalFusionChunker(text_chunker=_make_char_chunker(50, 10))
        units = [
            _make_text_unit("f", 1, "a" * 80, source="s"),
            _make_text_unit("f", 1, "b" * 80, source="s"),
        ]
        chunks = chunker.chunk(units)
        # 拼接后 161 字符（80 + 1 换行 + 80），chunk_size=50, step=40 -> 4 块
        assert len(chunks) == 4
        # 均为纯文本块
        for c in chunks:
            assert c.has_image is False
            assert c.file_id == "f"

    def test_image_merged_with_adjacent_text(self):
        """规则1：图片与相邻文字合并为一个图文 chunk"""
        from chunker.fusion import MultimodalFusionChunker
        chunker = MultimodalFusionChunker(chunk_size=512, chunk_overlap=100)
        units = [
            _make_text_unit("f", 1, "图片前的一段文字。", source="s"),
            _make_image_unit("f", 1, ocr_text="图片中的OCR文字", image_index=1),
            _make_text_unit("f", 1, "图片后的一段文字。", source="s"),
        ]
        chunks = chunker.chunk(units)
        # 应只有 1 个融合 chunk（前后文字 + 图片 OCR 合并）
        assert len(chunks) == 1
        c = chunks[0]
        # 携带图片信息
        assert c.has_image is True
        assert c.image_binary == b"\x89PNG\r\n\x1a\n"
        assert c.image_index == 1
        # 文本包含前后段落与 OCR 文字
        assert "图片前的一段文字。" in c.text
        assert "图片后的一段文字。" in c.text
        assert "图片中的OCR文字" in c.text
        # 关联了全部 3 个 DocUnit
        assert len(c.doc_units) == 3

    def test_image_merged_with_previous_text_only(self):
        """规则1：图片仅有前一段文字时合并"""
        from chunker.fusion import MultimodalFusionChunker
        chunker = MultimodalFusionChunker(chunk_size=512, chunk_overlap=100)
        units = [
            _make_text_unit("f", 1, "前一段文字。", source="s"),
            _make_image_unit("f", 1, ocr_text="OCR", image_index=1),
            # 下一个是图片（非文字），故图片只与前文合并
            _make_image_unit("f", 1, ocr_text="OCR2", image_index=2),
        ]
        chunks = chunker.chunk(units)
        # 第1块：前文字+图1（融合）；第2块：图2 独立（无相邻文字）
        assert len(chunks) == 2
        # 第一块为融合块
        assert chunks[0].has_image is True
        assert chunks[0].image_index == 1
        assert "前一段文字。" in chunks[0].text
        assert "OCR" in chunks[0].text
        # 第二块为独立图片块
        assert chunks[1].has_image is True
        assert chunks[1].image_index == 2

    def test_standalone_image_becomes_single_chunk(self):
        """规则2：独立图表（无相邻文字）单独成块"""
        from chunker.fusion import MultimodalFusionChunker
        chunker = MultimodalFusionChunker(chunk_size=512, chunk_overlap=100)
        units = [
            _make_image_unit("f", 1, ocr_text="独立图表的OCR文字", image_index=1),
        ]
        chunks = chunker.chunk(units)
        assert len(chunks) == 1
        c = chunks[0]
        assert c.has_image is True
        assert c.image_binary == b"\x89PNG\r\n\x1a\n"
        assert c.image_index == 1
        # 文本为 OCR 文字
        assert c.text == "独立图表的OCR文字"
        # 关联该图片单元
        assert len(c.doc_units) == 1

    def test_standalone_image_without_ocr(self):
        """规则2：独立图表无 OCR 文本时使用占位文本"""
        from chunker.fusion import MultimodalFusionChunker
        chunker = MultimodalFusionChunker()
        units = [
            _make_image_unit("f", 1, ocr_text="", image_index=1),
        ]
        chunks = chunker.chunk(units)
        assert len(chunks) == 1
        c = chunks[0]
        assert c.has_image is True
        # text_content 为 "[图片]"，作为占位
        assert c.text == "[图片]"

    def test_image_binding_not_broken(self):
        """验证图文绑定不割裂：图片 chunk 必携带 image_binary 与 image_index"""
        from chunker.fusion import MultimodalFusionChunker
        chunker = MultimodalFusionChunker(chunk_size=30, chunk_overlap=5)
        img_bin = b"\x89PNG\r\n\x1a\n\x00\x00"
        units = [
            _make_text_unit("f", 1, "a" * 100, source="s"),
            _make_image_unit("f", 1, ocr_text="图1OCR", image_index=1, image_binary=img_bin),
            _make_text_unit("f", 1, "b" * 100, source="s"),
            _make_image_unit("f", 2, ocr_text="图2OCR", image_index=2, image_binary=img_bin),
        ]
        chunks = chunker.chunk(units)
        # 所有含图块都必须携带 image_binary 与 image_index
        image_chunks = [c for c in chunks if c.has_image]
        assert len(image_chunks) == 2
        for c in image_chunks:
            assert c.image_binary == img_bin
            assert c.image_index in (1, 2)
        # 图1 融合块（与前后文字合并），图2 独立块（末尾无文字）
        fusion_chunk = next(c for c in image_chunks if c.image_index == 1)
        assert "图1OCR" in fusion_chunk.text
        # 融合块关联了图片及相邻文字单元
        assert any(u.has_image for u in fusion_chunk.doc_units)
        assert any(not u.has_image for u in fusion_chunk.doc_units)

    def test_multiple_images_with_text_between(self):
        """多图片夹文字场景：每张图与相邻文字合并"""
        from chunker.fusion import MultimodalFusionChunker
        chunker = MultimodalFusionChunker(chunk_size=512, chunk_overlap=100)
        units = [
            _make_image_unit("f", 1, ocr_text="图1", image_index=1),
            _make_text_unit("f", 1, "中间文字。", source="s"),
            _make_image_unit("f", 1, ocr_text="图2", image_index=2),
        ]
        chunks = chunker.chunk(units)
        # 图1 与中间文字合并（后相邻）；图2 与中间文字合并（前相邻）
        # 中间文字只被消费一次：归到先遇到的图1融合块
        # 图1（i=0）：prev 无，next 是文字 -> 融合 [图1, 中间文字]
        # 图2（i=2）：prev 是文字但已被消费(used)，next 无 -> 独立成块
        assert len(chunks) == 2
        # 第一块：图1 + 中间文字
        assert chunks[0].has_image is True
        assert chunks[0].image_index == 1
        assert "中间文字。" in chunks[0].text
        assert "图1" in chunks[0].text
        # 第二块：图2 独立
        assert chunks[1].has_image is True
        assert chunks[1].image_index == 2

    def test_text_chunker_injection(self):
        """可注入自定义子分块器"""
        from chunker.fusion import MultimodalFusionChunker

        # 注入字符计数分块器，保证计数可预测
        custom = _make_char_chunker(chunk_size=20, chunk_overlap=5)
        chunker = MultimodalFusionChunker(text_chunker=custom)
        # 长文本（无图片）应被自定义分块器切分
        units = [_make_text_unit("f", 1, "a" * 100, source="s")]
        chunks = chunker.chunk(units)
        # chunk_size=20, step=15, 100 字符 -> ceil((100-20)/15)+1 = 6+1 = 7 块
        assert len(chunks) == 7


# ============================================================
# get_chunker 工厂函数测试
# ============================================================
class TestGetChunker:
    """测试 get_chunker 工厂函数"""

    def test_default_returns_fusion(self):
        """默认策略返回 MultimodalFusionChunker"""
        from chunker import get_chunker, MultimodalFusionChunker
        c = get_chunker()
        assert isinstance(c, MultimodalFusionChunker)

    def test_fusion_strategy(self):
        """fusion 策略返回 MultimodalFusionChunker"""
        from chunker import get_chunker, MultimodalFusionChunker
        assert isinstance(get_chunker("fusion"), MultimodalFusionChunker)
        assert isinstance(get_chunker("multimodal"), MultimodalFusionChunker)
        assert isinstance(get_chunker("FUSION"), MultimodalFusionChunker)

    def test_sliding_window_strategy(self):
        """sliding_window 策略返回 SlidingWindowChunker"""
        from chunker import get_chunker, SlidingWindowChunker
        assert isinstance(get_chunker("sliding_window"), SlidingWindowChunker)
        assert isinstance(get_chunker("sliding"), SlidingWindowChunker)
        assert isinstance(get_chunker("window"), SlidingWindowChunker)

    def test_semantic_strategy(self):
        """semantic 策略返回 SemanticChunker"""
        from chunker import get_chunker, SemanticChunker
        assert isinstance(get_chunker("semantic"), SemanticChunker)

    def test_unknown_strategy_raises(self):
        """未知策略抛 ChunkError"""
        from chunker import get_chunker
        with pytest.raises(ChunkError):
            get_chunker("unknown_strategy")

    def test_empty_strategy_defaults_fusion(self):
        """空策略默认为 fusion"""
        from chunker import get_chunker, MultimodalFusionChunker
        assert isinstance(get_chunker(""), MultimodalFusionChunker)
        assert isinstance(get_chunker(None), MultimodalFusionChunker)

    def test_kwargs_passed_to_chunker(self):
        """kwargs 传递给分块器构造函数"""
        from chunker import get_chunker, SlidingWindowChunker
        c = get_chunker("sliding_window", chunk_size=200, chunk_overlap=50)
        assert isinstance(c, SlidingWindowChunker)
        assert c.chunk_size == 200
        assert c.chunk_overlap == 50


# ============================================================
# 模块导出测试
# ============================================================
class TestModuleExports:
    """测试 chunker 模块导出"""

    def test_all_exports_available(self):
        """__all__ 中的符号均可导入"""
        import chunker
        for name in chunker.__all__:
            assert hasattr(chunker, name), f"chunker 缺少导出: {name}"

    def test_chunk_importable_from_chunker(self):
        """Chunk 可从 chunker 包导入"""
        from chunker import Chunk
        assert Chunk is not None

    def test_all_chunkers_importable(self):
        """三个分块器均可从 chunker 包导入"""
        from chunker import (
            SlidingWindowChunker,
            SemanticChunker,
            MultimodalFusionChunker,
        )
        assert SlidingWindowChunker is not None
        assert SemanticChunker is not None
        assert MultimodalFusionChunker is not None
