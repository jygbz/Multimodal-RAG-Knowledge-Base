"""PDF 解析器模块

使用 pdfplumber 提取文字、表格、图片坐标与页码。
对扫描 PDF（单页文字过少）标记需要 OCR，可调用 OCRParser 做全页 OCR。
"""
import io
from typing import List, Optional

from utils import get_logger, ParseError
from parser.base import BaseParser
from parser.models import DocUnit
from parser.ocr_parser import OCRParser


logger = get_logger(__name__)

# 单页文字少于该阈值则视为扫描页，需要 OCR
_SCAN_TEXT_THRESHOLD = 10


def _check_pdfplumber() -> bool:
    """检查 pdfplumber 是否可用"""
    try:
        import pdfplumber  # noqa: F401
        return True
    except ImportError:
        return False


class PDFParser(BaseParser):
    """PDF 解析器

    使用 pdfplumber 提取：
      - 每页文字
      - 表格（转为文本拼接）
      - 图片位置（记录坐标，二进制可选提取）
    对扫描页（文字过少）调用 OCRParser 做全页 OCR。
    """

    supported_extensions = [".pdf"]

    def __init__(self, ocr_parser: Optional[OCRParser] = None):
        """初始化 PDF 解析器

        Args:
            ocr_parser: 可选的 OCR 解析器实例，用于扫描页 OCR；
                        为 None 时按需懒加载创建
        """
        self._ocr_parser = ocr_parser
        self._pdfplumber_checked: Optional[bool] = None

    # ------------------------------------------------------------------
    # 依赖检查
    # ------------------------------------------------------------------
    def _ensure_pdfplumber(self) -> None:
        """确保 pdfplumber 可用"""
        if self._pdfplumber_checked is None:
            self._pdfplumber_checked = _check_pdfplumber()
            if not self._pdfplumber_checked:
                logger.error("pdfplumber 未安装，无法解析 PDF")
        if not self._pdfplumber_checked:
            raise ParseError("pdfplumber 未安装，请安装 pdfplumber 后重试")

    def _get_ocr_parser(self) -> OCRParser:
        """懒加载获取 OCR 解析器"""
        if self._ocr_parser is None:
            self._ocr_parser = OCRParser()
        return self._ocr_parser

    # ------------------------------------------------------------------
    # 主解析入口
    # ------------------------------------------------------------------
    def parse(self, file_path: str) -> List[DocUnit]:
        """解析 PDF 文件

        Args:
            file_path: PDF 文件路径

        Returns:
            DocUnit 列表，每页一个或多个单元（文字单元 + 图片单元）
        """
        self.validate_file(file_path)
        self._ensure_pdfplumber()

        import pdfplumber

        file_id = self.make_file_id(file_path)
        source = self.make_source(file_path)
        units: List[DocUnit] = []

        try:
            with pdfplumber.open(file_path) as pdf:
                for page_idx, page in enumerate(pdf.pages, start=1):
                    try:
                        page_units = self._parse_page(page, page_idx, file_id, source)
                        units.extend(page_units)
                    except Exception as e:
                        # 单页解析失败不影响其他页
                        logger.warning("PDF 第 %d 页解析失败: %s", page_idx, e)
        except Exception as e:
            raise ParseError(f"PDF 文件解析失败: {file_path} ({e})", cause=e) from e

        logger.info("PDF 解析完成: %s，共 %d 个单元", file_path, len(units))
        return units

    # ------------------------------------------------------------------
    # 单页解析
    # ------------------------------------------------------------------
    def _parse_page(self, page, page_num: int, file_id: str, source: str) -> List[DocUnit]:
        """解析单页，返回该页的 DocUnit 列表"""
        units: List[DocUnit] = []

        # 1. 提取文字
        text = page.extract_text() or ""
        text = text.strip()

        # 2. 提取表格并转为文本
        table_text = self._extract_tables_text(page)
        if table_text:
            text = f"{text}\n{table_text}".strip() if text else table_text

        # 3. 判断是否为扫描页（文字过少）
        is_scan_page = len(text) < _SCAN_TEXT_THRESHOLD
        if is_scan_page:
            logger.info("PDF 第 %d 页文字过少（%d 字符），尝试 OCR", page_num, len(text))
            ocr_text = self._ocr_page(page, page_num)
            if ocr_text:
                text = ocr_text

        # 4. 文字单元（即使有图片，文字也单独成单元）
        if text:
            units.append(DocUnit(
                file_id=file_id,
                page_num=page_num,
                text_content=text,
                source=source,
            ))

        # 5. 提取图片（记录位置，二进制可选）
        image_units = self._extract_images(page, page_num, file_id, source)
        units.extend(image_units)

        # 6. 若该页既无文字也无图片，仍输出一个空文本单元以保留页码信息
        if not units:
            units.append(DocUnit(
                file_id=file_id,
                page_num=page_num,
                text_content="",
                source=source,
            ))

        return units

    # ------------------------------------------------------------------
    # 表格提取
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_tables_text(page) -> str:
        """提取页面表格并转为文本

        每个表格按行拼接，单元格以制表符分隔，行以换行分隔。
        """
        try:
            tables = page.extract_tables()
        except Exception:
            return ""
        if not tables:
            return ""

        parts = []
        for table in tables:
            if not table:
                continue
            for row in table:
                # 过滤空行
                cells = [str(c).strip() if c is not None else "" for c in row]
                if any(cells):
                    parts.append("\t".join(cells))
        return "\n".join(parts)

    # ------------------------------------------------------------------
    # 图片提取
    # ------------------------------------------------------------------
    def _extract_images(self, page, page_num: int, file_id: str, source: str) -> List[DocUnit]:
        """提取页面图片，记录位置索引

        注意：pdfplumber 的 page.images 返回图片元信息（含坐标），
        但不直接提供二进制。这里仅记录图片索引与位置信息，
        二进制提取需要更复杂的处理（从页面对象流提取），
        当前实现保留 image_binary=None，下游如需图片可另行处理。
        """
        units: List[DocUnit] = []
        try:
            images = page.images or []
        except Exception:
            images = []

        for img_idx, img_info in enumerate(images, start=1):
            try:
                # 记录图片位置信息到 text_content，便于溯源
                x0 = img_info.get("x0", 0)
                top = img_info.get("top", 0)
                x1 = img_info.get("x1", 0)
                bottom = img_info.get("bottom", 0)
                position_text = f"[图片位置: x0={x0:.1f}, top={top:.1f}, x1={x1:.1f}, bottom={bottom:.1f}]"
                units.append(DocUnit(
                    file_id=file_id,
                    page_num=page_num,
                    text_content=position_text,
                    source=source,
                    image_binary=None,
                    image_ocr_text="",
                    image_index=img_idx,
                ))
            except Exception as e:
                logger.warning("PDF 第 %d 页第 %d 张图片信息提取失败: %s", page_num, img_idx, e)
        return units

    # ------------------------------------------------------------------
    # 扫描页 OCR
    # ------------------------------------------------------------------
    def _ocr_page(self, page, page_num: int) -> str:
        """对扫描页做 OCR

        当前实现：尝试将页面渲染为图片后 OCR。
        pdfplumber 本身不直接提供页面转图片功能，需要 pdf2image 或 PyMuPDF。
        若这些依赖不可用，则记录日志并返回空字符串（优雅降级）。
        """
        try:
            page_image = self._render_page_to_image(page)
            if page_image is None:
                logger.warning("PDF 第 %d 页无法渲染为图片，跳过 OCR", page_num)
                return ""
            ocr = self._get_ocr_parser()
            return ocr.ocr_pdf_page(page_image)
        except ParseError as e:
            logger.warning("PDF 第 %d 页 OCR 失败（依赖不可用）: %s", page_num, e)
            return ""
        except Exception as e:
            logger.warning("PDF 第 %d 页 OCR 失败: %s", page_num, e)
            return ""

    @staticmethod
    def _render_page_to_image(page) -> Optional[bytes]:
        """将 PDF 页面渲染为图片二进制

        优先使用 PyMuPDF (fitz)，其次 pdf2image。
        均不可用时返回 None。
        """
        # 尝试 PyMuPDF
        try:
            import fitz  # type: ignore
            # page 对象来自 pdfplumber，需重新通过 fitz 打开
            # 这里通过 page.pdf.stream 获取原始字节流
            stream = getattr(page, "pdf", None)
            if stream is not None and hasattr(stream, "stream"):
                raw = stream.stream
                if hasattr(raw, "read"):
                    raw_bytes = raw.read()
                    doc = fitz.open(stream=raw_bytes, filetype="pdf")
                    # pdfplumber 的 page.page_number 从 0 开始
                    page_idx = getattr(page, "page_number", 0)
                    fitz_page = doc[page_idx]
                    pix = fitz_page.get_pixmap(dpi=200)
                    return pix.tobytes("png")
        except Exception as e:
            logger.debug("PyMuPDF 渲染页面失败: %s", e)

        # 尝试 pdf2image
        try:
            from pdf2image import convert_from_bytes  # type: ignore
            stream = getattr(page, "pdf", None)
            if stream is not None and hasattr(stream, "stream"):
                raw = stream.stream
                if hasattr(raw, "read"):
                    raw_bytes = raw.read()
                    page_idx = getattr(page, "page_number", 0)
                    images = convert_from_bytes(raw_bytes, first_page=page_idx + 1, last_page=page_idx + 1, dpi=200)
                    if images:
                        out = io.BytesIO()
                        images[0].save(out, format="PNG")
                        return out.getvalue()
        except Exception as e:
            logger.debug("pdf2image 渲染页面失败: %s", e)

        return None
