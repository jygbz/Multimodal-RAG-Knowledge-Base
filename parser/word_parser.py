"""Word 解析器模块

使用 python-docx 提取正文段落与内嵌图片。
段落位置以段落索引表示（page_num 字段复用为段落索引）。
"""
from typing import List, Optional

from utils import get_logger, ParseError
from parser.base import BaseParser
from parser.models import DocUnit
from parser.ocr_parser import OCRParser


logger = get_logger(__name__)


def _check_docx() -> bool:
    """检查 python-docx 是否可用"""
    try:
        import docx  # noqa: F401
        return True
    except ImportError:
        return False


class WordParser(BaseParser):
    """Word（.docx）解析器

    使用 python-docx 提取：
      - 段落文本（page_num 字段复用为段落索引）
      - 内嵌图片二进制（通过 document.part.related_parts 获取）
      - 图片所在段落位置（image_index 标记段落内图片序号）
    """

    supported_extensions = [".docx"]

    def __init__(self, ocr_parser: Optional[OCRParser] = None):
        """初始化 Word 解析器

        Args:
            ocr_parser: 可选 OCR 解析器，用于识别图片内文字
        """
        self._ocr_parser = ocr_parser
        self._docx_checked: Optional[bool] = None

    # ------------------------------------------------------------------
    # 依赖检查
    # ------------------------------------------------------------------
    def _ensure_docx(self) -> None:
        """确保 python-docx 可用"""
        if self._docx_checked is None:
            self._docx_checked = _check_docx()
            if not self._docx_checked:
                logger.error("python-docx 未安装，无法解析 Word 文件")
        if not self._docx_checked:
            raise ParseError("python-docx 未安装，请安装 python-docx 后重试")

    def _get_ocr_parser(self) -> OCRParser:
        """懒加载获取 OCR 解析器"""
        if self._ocr_parser is None:
            self._ocr_parser = OCRParser()
        return self._ocr_parser

    # ------------------------------------------------------------------
    # 主解析入口
    # ------------------------------------------------------------------
    def parse(self, file_path: str) -> List[DocUnit]:
        """解析 Word 文件

        Args:
            file_path: .docx 文件路径

        Returns:
            DocUnit 列表：每个非空段落一个文字单元，每张内嵌图片一个图片单元
        """
        self.validate_file(file_path)
        self._ensure_docx()

        from docx import Document
        from docx.oxml.ns import qn

        file_id = self.make_file_id(file_path)
        source = self.make_source(file_path)
        units: List[DocUnit] = []

        try:
            doc = Document(file_path)
        except Exception as e:
            raise ParseError(f"Word 文件打开失败: {file_path} ({e})", cause=e) from e

        # 收集所有内嵌图片二进制（按出现顺序）
        image_binaries = self._extract_all_images(doc)

        # 遍历段落，page_num 复用为段落索引（从 1 开始）
        image_counter = 0  # 已绑定的图片计数
        for para_idx, para in enumerate(doc.paragraphs, start=1):
            text = para.text.strip() if para.text else ""

            # 检查段落内是否包含图片（通过 XML 标记 blip 引用）
            para_image_count = self._count_images_in_paragraph(para)

            if text:
                units.append(DocUnit(
                    file_id=file_id,
                    page_num=para_idx,
                    text_content=text,
                    source=source,
                ))

            # 为段落内的图片生成图片单元
            for _ in range(para_image_count):
                image_counter += 1
                img_binary = None
                if image_counter <= len(image_binaries):
                    img_binary = image_binaries[image_counter - 1]
                # 对图片做 OCR（若可用）
                ocr_text = ""
                if img_binary:
                    try:
                        ocr_text = self._get_ocr_parser().ocr_image(img_binary)
                    except ParseError as e:
                        logger.warning("Word 第 %d 段第 %d 张图片 OCR 失败: %s", para_idx, image_counter, e)
                    except Exception as e:
                        logger.warning("Word 第 %d 段第 %d 张图片 OCR 失败: %s", para_idx, image_counter, e)

                units.append(DocUnit(
                    file_id=file_id,
                    page_num=para_idx,
                    text_content="[内嵌图片]",
                    source=source,
                    image_binary=img_binary,
                    image_ocr_text=ocr_text,
                    image_index=image_counter,
                ))

        logger.info("Word 解析完成: %s，共 %d 个单元", file_path, len(units))
        return units

    # ------------------------------------------------------------------
    # 图片提取辅助
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_all_images(doc) -> List[bytes]:
        """提取文档中所有内嵌图片二进制（按 relationship 顺序）"""
        images: List[bytes] = []
        try:
            for rel in doc.part.rels.values():
                if "image" in rel.reltype:
                    try:
                        images.append(rel.target_part.blob)
                    except Exception as e:
                        logger.debug("Word 图片二进制提取失败: %s", e)
        except Exception as e:
            logger.warning("Word 图片提取失败: %s", e)
        return images

    @staticmethod
    def _count_images_in_paragraph(para) -> int:
        """统计段落内图片数量（通过 a:blip 引用计数）"""
        try:
            from docx.oxml.ns import qn
            # 段落 XML 中的图片引用标记
            blips = para._element.findall(".//" + qn("a:blip"))
            return len(blips)
        except Exception:
            return 0
