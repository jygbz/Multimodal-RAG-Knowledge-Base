"""独立图片解析器模块

支持 PNG/JPG/JPEG 图片文件，将「图片本体 + OCR 识别文本」
打包为一个 DocUnit 图文单元。
"""
import os
from typing import List, Optional

from utils import get_logger, ParseError
from parser.base import BaseParser
from parser.models import DocUnit
from parser.ocr_parser import OCRParser


logger = get_logger(__name__)


class ImageParser(BaseParser):
    """独立图片解析器

    支持 PNG/JPG/JPEG，将图片二进制与 OCR 识别文本打包为单个 DocUnit。
    """

    supported_extensions = [".png", ".jpg", ".jpeg"]

    def __init__(self, ocr_parser: Optional[OCRParser] = None):
        """初始化图片解析器

        Args:
            ocr_parser: 可选 OCR 解析器，为 None 时懒加载
        """
        self._ocr_parser = ocr_parser

    def _get_ocr_parser(self) -> OCRParser:
        """懒加载获取 OCR 解析器"""
        if self._ocr_parser is None:
            self._ocr_parser = OCRParser()
        return self._ocr_parser

    # ------------------------------------------------------------------
    # 主解析入口
    # ------------------------------------------------------------------
    def parse(self, file_path: str) -> List[DocUnit]:
        """解析图片文件

        Args:
            file_path: 图片文件路径（PNG/JPG/JPEG）

        Returns:
            包含单个 DocUnit 的列表（图片本体 + OCR 文本）
        """
        self.validate_file(file_path)

        # 校验扩展名
        ext = os.path.splitext(file_path)[1].lower()
        if ext not in self.supported_extensions:
            raise ParseError(f"不支持的图片格式: {ext}（仅支持 {self.supported_extensions}）")

        file_id = self.make_file_id(file_path)
        source = self.make_source(file_path)

        # 读取图片二进制
        try:
            with open(file_path, "rb") as f:
                image_binary = f.read()
        except Exception as e:
            raise ParseError(f"图片读取失败: {file_path} ({e})", cause=e) from e

        if not image_binary:
            raise ParseError(f"图片内容为空: {file_path}")

        # OCR 识别图片内文字
        ocr_text = ""
        try:
            ocr_text = self._get_ocr_parser().ocr_image(image_binary)
        except ParseError as e:
            logger.warning("图片 OCR 失败（依赖不可用）: %s", e)
        except Exception as e:
            logger.warning("图片 OCR 失败: %s", e)

        # 打包为单个图文单元（图片文件 page_num 默认为 1）
        unit = DocUnit(
            file_id=file_id,
            page_num=1,
            text_content="[图片文件]" + os.path.basename(file_path),
            source=source,
            image_binary=image_binary,
            image_ocr_text=ocr_text,
            image_index=1,
        )

        logger.info("图片解析完成: %s，OCR 文字长度=%d", file_path, len(ocr_text))
        return [unit]
