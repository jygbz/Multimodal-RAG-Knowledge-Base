"""解析器模块单元测试

覆盖：
  - DocUnit 数据结构创建
  - get_parser 工厂函数对不同扩展名返回正确解析器
  - PDF/Word/图片解析器（依赖未安装时 skip）
  - OCR 解析器的图片预处理方法（二值化等，不依赖 PaddleOCR）
"""
import os
import struct
import zlib
from io import BytesIO
from unittest import mock

import pytest

# 确保项目根目录在 sys.path 中（pytest 从项目根运行时通常已配置）
# 这里通过 conftest 或 sys.path 注入均可，本测试文件假定项目根在 path 中

from parser.models import DocUnit
from parser.base import BaseParser
from utils import ParseError


# ============================================================
# 依赖可用性探测（用于条件 skip）
# ============================================================
def _has_module(name: str) -> bool:
    """探测模块是否可导入"""
    import importlib.util
    return importlib.util.find_spec(name) is not None


HAS_PDFPLUMBER = _has_module("pdfplumber")
HAS_DOCX = _has_module("docx")
HAS_PIL = _has_module("PIL")
HAS_PADDLEOCR = _has_module("paddleocr")
HAS_EASYOCR = _has_module("easyocr")


# ============================================================
# DocUnit 数据结构测试
# ============================================================
class TestDocUnit:
    """测试 DocUnit 数据结构"""

    def test_create_text_only_unit(self):
        """测试创建纯文本 DocUnit"""
        unit = DocUnit(
            file_id="/tmp/test.pdf",
            page_num=1,
            text_content="这是一段测试文本",
            source="test.pdf|/tmp/test.pdf",
        )
        assert unit.file_id == "/tmp/test.pdf"
        assert unit.page_num == 1
        assert unit.text_content == "这是一段测试文本"
        assert unit.source == "test.pdf|/tmp/test.pdf"
        assert unit.image_binary is None
        assert unit.image_ocr_text == ""
        assert unit.image_index is None
        assert unit.has_image is False
        assert unit.is_text_only is True

    def test_create_image_unit(self):
        """测试创建图文绑定 DocUnit"""
        unit = DocUnit(
            file_id="/tmp/test.png",
            page_num=1,
            text_content="[图片文件]",
            source="test.png|/tmp/test.png",
            image_binary=b"\x89PNG\r\n\x1a\n",
            image_ocr_text="图片中的文字",
            image_index=1,
        )
        assert unit.image_binary == b"\x89PNG\r\n\x1a\n"
        assert unit.image_ocr_text == "图片中的文字"
        assert unit.image_index == 1
        assert unit.has_image is True
        assert unit.is_text_only is False

    def test_default_values(self):
        """测试默认值"""
        unit = DocUnit(
            file_id="id1",
            page_num=2,
            text_content="text",
            source="src",
        )
        assert unit.image_binary is None
        assert unit.image_ocr_text == ""
        assert unit.image_index is None

    def test_empty_file_id_raises(self):
        """file_id 为空应抛出 ValueError"""
        with pytest.raises(ValueError):
            DocUnit(file_id="", page_num=1, text_content="t", source="s")

    def test_invalid_page_num_raises(self):
        """page_num 小于 1 应抛出 ValueError"""
        with pytest.raises(ValueError):
            DocUnit(file_id="id", page_num=0, text_content="t", source="s")
        with pytest.raises(ValueError):
            DocUnit(file_id="id", page_num=-1, text_content="t", source="s")


# ============================================================
# BaseParser 抽象基类测试
# ============================================================
class TestBaseParser:
    """测试 BaseParser 抽象基类"""

    def test_cannot_instantiate_abstract(self):
        """BaseParser 是抽象类，不能直接实例化"""
        with pytest.raises(TypeError):
            BaseParser()

    def test_subclass_must_implement_parse(self):
        """子类未实现 parse 方法不能实例化"""

        class IncompleteParser(BaseParser):
            pass

        with pytest.raises(TypeError):
            IncompleteParser()

    def test_subclass_with_parse(self):
        """子类实现 parse 方法可正常实例化"""

        class DummyParser(BaseParser):
            supported_extensions = [".dummy"]

            def parse(self, file_path: str):
                return []

        p = DummyParser()
        assert p.parse("/some/path") == []

    def test_validate_file_not_exist(self, tmp_path):
        """validate_file 对不存在文件抛 ParseError"""
        with pytest.raises(ParseError):
            BaseParser.validate_file(str(tmp_path / "not_exist.txt"))

    def test_make_file_id_and_source(self, tmp_path):
        """make_file_id 与 make_source 返回正确格式"""
        f = tmp_path / "test.txt"
        f.write_text("hello", encoding="utf-8")
        file_id = BaseParser.make_file_id(str(f))
        source = BaseParser.make_source(str(f))
        assert os.path.isabs(file_id)
        assert source.startswith("test.txt|")
        assert os.path.isabs(source.split("|", 1)[1])


# ============================================================
# get_parser 工厂函数测试
# ============================================================
class TestGetParser:
    """测试 get_parser 工厂函数"""

    def test_pdf_extension(self):
        """PDF 扩展名返回 PDFParser"""
        from parser import get_parser
        from parser.pdf_parser import PDFParser
        p = get_parser("/tmp/test.pdf")
        assert isinstance(p, PDFParser)

    def test_docx_extension(self):
        """docx 扩展名返回 WordParser"""
        from parser import get_parser
        from parser.word_parser import WordParser
        p = get_parser("/tmp/test.docx")
        assert isinstance(p, WordParser)

    def test_png_extension(self):
        """png 扩展名返回 ImageParser"""
        from parser import get_parser
        from parser.image_parser import ImageParser
        p = get_parser("/tmp/test.png")
        assert isinstance(p, ImageParser)

    def test_jpg_extension(self):
        """jpg 扩展名返回 ImageParser"""
        from parser import get_parser
        from parser.image_parser import ImageParser
        p = get_parser("/tmp/test.jpg")
        assert isinstance(p, ImageParser)

    def test_jpeg_extension(self):
        """jpeg 扩展名返回 ImageParser"""
        from parser import get_parser
        from parser.image_parser import ImageParser
        p = get_parser("/tmp/test.jpeg")
        assert isinstance(p, ImageParser)

    def test_uppercase_extension(self):
        """大写扩展名也能识别"""
        from parser import get_parser
        from parser.image_parser import ImageParser
        p = get_parser("/tmp/TEST.PNG")
        assert isinstance(p, ImageParser)

    def test_unsupported_extension_raises(self):
        """不支持的扩展名抛 ParseError"""
        from parser import get_parser
        with pytest.raises(ParseError):
            get_parser("/tmp/test.txt")

    def test_empty_path_raises(self):
        """空路径抛 ParseError"""
        from parser import get_parser
        with pytest.raises(ParseError):
            get_parser("")


# ============================================================
# OCR 解析器图片预处理测试（不依赖 PaddleOCR）
# ============================================================
def _make_png_bytes(width: int = 10, height: int = 10, color: int = 128) -> bytes:
    """生成一个简单的 PNG 图片二进制（纯色）

    Args:
        width: 宽
        height: 高
        color: 灰度值 0-255

    Returns:
        PNG 格式字节
    """
    if not HAS_PIL:
        return b""
    from PIL import Image
    img = Image.new("L", (width, height), color=color)
    out = BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


@pytest.mark.skipif(not HAS_PIL, reason="Pillow 未安装，跳过图片预处理测试")
class TestOCRParserPreprocess:
    """测试 OCRParser 的图片预处理方法（不依赖 PaddleOCR）"""

    def test_preprocess_returns_bytes(self):
        """预处理返回 bytes 类型"""
        from parser.ocr_parser import OCRParser
        ocr = OCRParser()
        img = _make_png_bytes(color=128)
        result = ocr.preprocess_image(img, binarize=True, denoise=True)
        assert isinstance(result, bytes)
        assert len(result) > 0

    def test_preprocess_binarize(self):
        """二值化后图片可被 PIL 重新打开"""
        from parser.ocr_parser import OCRParser
        from PIL import Image
        ocr = OCRParser()
        img = _make_png_bytes(color=128)
        result = ocr.preprocess_image(img, binarize=True, denoise=False)
        # 验证返回的是合法 PNG
        out_img = Image.open(BytesIO(result))
        assert out_img.format == "PNG"

    def test_preprocess_denoise_only(self):
        """仅降噪（不二值化）返回合法图片"""
        from parser.ocr_parser import OCRParser
        from PIL import Image
        ocr = OCRParser()
        img = _make_png_bytes(color=200)
        result = ocr.preprocess_image(img, binarize=False, denoise=True)
        out_img = Image.open(BytesIO(result))
        assert out_img.format == "PNG"

    def test_preprocess_no_op(self):
        """binarize=False, denoise=False 仍返回合法图片（仅转灰度）"""
        from parser.ocr_parser import OCRParser
        from PIL import Image
        ocr = OCRParser()
        img = _make_png_bytes(color=100)
        result = ocr.preprocess_image(img, binarize=False, denoise=False)
        out_img = Image.open(BytesIO(result))
        assert out_img.mode == "L"

    def test_preprocess_invalid_image_raises(self):
        """无效图片二进制应抛 ParseError"""
        from parser.ocr_parser import OCRParser
        ocr = OCRParser()
        with pytest.raises(ParseError):
            ocr.preprocess_image(b"not an image", binarize=True)

    def test_engine_type_initially_none(self):
        """OCR 引擎初始未加载"""
        from parser.ocr_parser import OCRParser
        ocr = OCRParser()
        assert ocr.engine_type is None

    def test_ocr_image_empty_returns_empty(self):
        """空图片二进制返回空字符串（不触发引擎初始化）"""
        from parser.ocr_parser import OCRParser
        ocr = OCRParser()
        assert ocr.ocr_image(b"") == ""


# ============================================================
# PDF 解析器测试
# ============================================================
@pytest.mark.skipif(not HAS_PDFPLUMBER, reason="pdfplumber 未安装，跳过 PDF 解析测试")
class TestPDFParser:
    """测试 PDFParser"""

    def test_parse_nonexistent_file(self, tmp_path):
        """解析不存在的文件抛 ParseError"""
        from parser.pdf_parser import PDFParser
        parser = PDFParser()
        with pytest.raises(ParseError):
            parser.parse(str(tmp_path / "not_exist.pdf"))

    def test_parse_simple_pdf(self, tmp_path):
        """解析简单 PDF（含文字）"""
        # 尝试生成一个简单的 PDF
        pdf_bytes = self._make_simple_pdf()
        if pdf_bytes is None:
            pytest.skip("无法生成测试 PDF（reportlab 不可用）")
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(pdf_bytes)

        from parser.pdf_parser import PDFParser
        parser = PDFParser()
        units = parser.parse(str(pdf_path))
        assert isinstance(units, list)
        # 至少有一个单元
        assert len(units) >= 1
        # 第一个单元应包含文字
        assert any(u.text_content for u in units)

    @staticmethod
    def _make_simple_pdf():
        """生成简单 PDF（需要 reportlab）"""
        try:
            from reportlab.pdfgen import canvas  # type: ignore
            from reportlab.lib.pagesizes import A4  # type: ignore
        except ImportError:
            return None
        out = BytesIO()
        c = canvas.Canvas(out, pagesize=A4)
        c.drawString(100, 750, "Hello, this is a test PDF document.")
        c.drawString(100, 730, "Second line of text content.")
        c.showPage()
        c.save()
        return out.getvalue()


# ============================================================
# Word 解析器测试
# ============================================================
@pytest.mark.skipif(not HAS_DOCX, reason="python-docx 未安装，跳过 Word 解析测试")
class TestWordParser:
    """测试 WordParser"""

    def test_parse_nonexistent_file(self, tmp_path):
        """解析不存在的文件抛 ParseError"""
        from parser.word_parser import WordParser
        parser = WordParser()
        with pytest.raises(ParseError):
            parser.parse(str(tmp_path / "not_exist.docx"))

    def test_parse_simple_docx(self, tmp_path):
        """解析简单 docx（含文字段落）"""
        docx_bytes = self._make_simple_docx()
        if docx_bytes is None:
            pytest.skip("无法生成测试 docx")
        docx_path = tmp_path / "test.docx"
        docx_path.write_bytes(docx_bytes)

        from parser.word_parser import WordParser
        parser = WordParser()
        units = parser.parse(str(docx_path))
        assert isinstance(units, list)
        assert len(units) >= 1
        # 至少有一个文字单元
        text_units = [u for u in units if u.text_content and u.text_content != "[内嵌图片]"]
        assert len(text_units) >= 1

    @staticmethod
    def _make_simple_docx():
        """生成简单 docx"""
        try:
            from docx import Document
        except ImportError:
            return None
        doc = Document()
        doc.add_paragraph("这是第一段测试文本。")
        doc.add_paragraph("这是第二段测试文本。")
        out = BytesIO()
        doc.save(out)
        return out.getvalue()


# ============================================================
# 图片解析器测试
# ============================================================
class TestImageParser:
    """测试 ImageParser"""

    def test_parse_nonexistent_file(self, tmp_path):
        """解析不存在的文件抛 ParseError"""
        from parser.image_parser import ImageParser
        parser = ImageParser()
        with pytest.raises(ParseError):
            parser.parse(str(tmp_path / "not_exist.png"))

    def test_parse_unsupported_extension(self, tmp_path):
        """不支持的扩展名抛 ParseError"""
        # 创建一个 txt 文件
        f = tmp_path / "test.txt"
        f.write_text("hello", encoding="utf-8")
        from parser.image_parser import ImageParser
        parser = ImageParser()
        with pytest.raises(ParseError):
            parser.parse(str(f))

    @pytest.mark.skipif(not HAS_PIL, reason="Pillow 未安装，跳过图片解析测试")
    def test_parse_png_image(self, tmp_path):
        """解析 PNG 图片"""
        img_bytes = _make_png_bytes(width=20, height=20, color=255)
        img_path = tmp_path / "test.png"
        img_path.write_bytes(img_bytes)

        from parser.image_parser import ImageParser
        parser = ImageParser()
        units = parser.parse(str(img_path))
        assert len(units) == 1
        unit = units[0]
        assert unit.page_num == 1
        assert unit.image_binary is not None
        assert unit.image_binary == img_bytes
        assert unit.image_index == 1
        # OCR 文本可能为空（无 OCR 引擎或图片无文字）
        assert isinstance(unit.image_ocr_text, str)

    @pytest.mark.skipif(not HAS_PIL, reason="Pillow 未安装，跳过图片解析测试")
    def test_parse_jpg_image(self, tmp_path):
        """解析 JPG 图片"""
        from PIL import Image
        img = Image.new("RGB", (20, 20), color=(255, 0, 0))
        out = BytesIO()
        img.save(out, format="JPEG")
        img_bytes = out.getvalue()
        img_path = tmp_path / "test.jpg"
        img_path.write_bytes(img_bytes)

        from parser.image_parser import ImageParser
        parser = ImageParser()
        units = parser.parse(str(img_path))
        assert len(units) == 1
        assert units[0].image_binary == img_bytes


# ============================================================
# parse_file 统一入口测试
# ============================================================
class TestParseFile:
    """测试 parse_file 统一入口"""

    def test_parse_file_unsupported(self, tmp_path):
        """不支持的扩展名抛 ParseError"""
        from parser import parse_file
        f = tmp_path / "test.txt"
        f.write_text("hello", encoding="utf-8")
        with pytest.raises(ParseError):
            parse_file(str(f))

    @pytest.mark.skipif(not HAS_PIL, reason="Pillow 未安装")
    def test_parse_file_png(self, tmp_path):
        """parse_file 解析 PNG"""
        from parser import parse_file
        img_bytes = _make_png_bytes()
        img_path = tmp_path / "test.png"
        img_path.write_bytes(img_bytes)
        units = parse_file(str(img_path))
        assert len(units) == 1
        assert units[0].image_binary == img_bytes
