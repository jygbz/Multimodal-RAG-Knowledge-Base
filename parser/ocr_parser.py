"""OCR 解析器模块

使用 PaddleOCR（首选）或 EasyOCR（备选）对图片或扫描 PDF 页面做文字识别。
PaddleOCR/EasyOCR 初始化采用懒加载，避免 import 时报错或耗时过长。
图片预处理（降噪、二值化）使用 Pillow 实现，不依赖 OCR 引擎。
"""
import io
from typing import Optional

from utils import get_logger, ParseError
from config import settings


logger = get_logger(__name__)


class OCRParser:
    """OCR 解析器：对图片二进制做文字识别

    特性：
      - PaddleOCR 优先，不可用时回退 EasyOCR
      - OCR 引擎懒加载（首次调用 ocr_* 方法时初始化）
      - 提供图片预处理（降噪、二值化），基于 Pillow，独立于 OCR 引擎
    """

    def __init__(self, lang: Optional[str] = None, use_gpu: Optional[bool] = None):
        """初始化 OCR 解析器配置（不初始化引擎）

        Args:
            lang: OCR 语言，默认取 settings.ocr.lang
            use_gpu: 是否使用 GPU，默认取 settings.ocr.use_gpu
        """
        ocr_cfg = settings.ocr
        self.lang = lang if lang is not None else ocr_cfg.lang
        self.use_gpu = use_gpu if use_gpu is not None else ocr_cfg.use_gpu
        # OCR 引擎实例（懒加载）
        self._engine = None
        # 引擎类型：paddleocr / easyocr / None
        self._engine_type: Optional[str] = None
        # Pillow 是否可用
        self._pil_available = self._check_pil()

    # ------------------------------------------------------------------
    # 依赖可用性检查
    # ------------------------------------------------------------------
    @staticmethod
    def _check_pil() -> bool:
        """检查 Pillow 是否可用"""
        try:
            import PIL  # noqa: F401
            return True
        except ImportError:
            logger.warning("Pillow 未安装，图片预处理功能不可用")
            return False

    @staticmethod
    def _check_paddleocr() -> bool:
        """检查 PaddleOCR 是否可用"""
        try:
            import paddleocr  # noqa: F401
            return True
        except ImportError:
            return False

    @staticmethod
    def _check_easyocr() -> bool:
        """检查 EasyOCR 是否可用"""
        try:
            import easyocr  # noqa: F401
            return True
        except ImportError:
            return False

    # ------------------------------------------------------------------
    # OCR 引擎懒加载
    # ------------------------------------------------------------------
    def _init_engine(self) -> None:
        """懒加载初始化 OCR 引擎

        优先 PaddleOCR，失败则回退 EasyOCR；两者均不可用则抛 ParseError。
        """
        if self._engine is not None:
            return

        # 优先尝试 PaddleOCR
        if settings.ocr.use_paddleocr and self._check_paddleocr():
            try:
                from paddleocr import PaddleOCR
                logger.info("初始化 PaddleOCR 引擎（lang=%s, use_gpu=%s）", self.lang, self.use_gpu)
                self._engine = PaddleOCR(use_angle_cls=True, lang=self.lang, use_gpu=self.use_gpu)
                self._engine_type = "paddleocr"
                return
            except Exception as e:
                logger.warning("PaddleOCR 初始化失败，尝试回退 EasyOCR: %s", e)

        # 回退 EasyOCR
        if self._check_easyocr():
            try:
                import easyocr
                easyocr_langs = settings.ocr.easyocr_lang or [self.lang]
                logger.info("初始化 EasyOCR 引擎（langs=%s, gpu=%s）", easyocr_langs, self.use_gpu)
                self._engine = easyocr.Reader(easyocr_langs, gpu=self.use_gpu)
                self._engine_type = "easyocr"
                return
            except Exception as e:
                logger.error("EasyOCR 初始化失败: %s", e)

        raise ParseError(
            "OCR 引擎不可用：未安装 paddleocr 或 easyocr，"
            "请安装 paddleocr（推荐）或 easyocr 后重试"
        )

    @property
    def engine_type(self) -> Optional[str]:
        """当前使用的 OCR 引擎类型"""
        return self._engine_type

    # ------------------------------------------------------------------
    # 图片预处理（基于 Pillow，独立于 OCR 引擎）
    # ------------------------------------------------------------------
    def preprocess_image(self, image: bytes, binarize: bool = True, denoise: bool = True) -> bytes:
        """图片预处理：降噪 + 二值化

        Args:
            image: 原始图片二进制
            binarize: 是否做二值化
            denoise: 是否做降噪

        Returns:
            处理后的图片二进制（PNG 格式）

        Raises:
            ParseError: Pillow 不可用或处理失败
        """
        if not self._pil_available:
            raise ParseError("Pillow 未安装，无法进行图片预处理")
        try:
            from PIL import Image, ImageFilter, ImageOps

            img = Image.open(io.BytesIO(image))
            # 转灰度
            if img.mode != "L":
                img = img.convert("L")
            # 降噪
            if denoise:
                img = img.filter(ImageFilter.MedianFilter(size=3))
            # 二值化（阈值 127）
            if binarize:
                img = img.point(lambda p: 255 if p > 127 else 0, mode="1")
                # 二值图转回 L 模式便于 OCR 引擎处理
                img = img.convert("L")
            out = io.BytesIO()
            img.save(out, format="PNG")
            return out.getvalue()
        except Exception as e:
            raise ParseError(f"图片预处理失败: {e}", cause=e) from e

    # ------------------------------------------------------------------
    # OCR 识别入口
    # ------------------------------------------------------------------
    def ocr_image(self, image: bytes, preprocess: bool = False) -> str:
        """对图片二进制做 OCR 识别

        Args:
            image: 图片二进制
            preprocess: 是否在 OCR 前做预处理

        Returns:
            识别出的文本（多行文本以换行拼接）
        """
        if not image:
            return ""

        # 预处理
        target = self.preprocess_image(image) if preprocess else image

        self._init_engine()
        return self._run_ocr(target)

    def ocr_pdf_page(self, page_image: bytes, preprocess: bool = False) -> str:
        """对 PDF 页面图片做 OCR

        与 ocr_image 实现一致，单独提供方法以便后续针对 PDF 页面做特殊处理。

        Args:
            page_image: PDF 页面渲染后的图片二进制
            preprocess: 是否预处理

        Returns:
            识别文本
        """
        return self.ocr_image(page_image, preprocess=preprocess)

    # ------------------------------------------------------------------
    # OCR 引擎调用（内部）
    # ------------------------------------------------------------------
    def _run_ocr(self, image: bytes) -> str:
        """调用 OCR 引擎识别图片，返回拼接文本"""
        try:
            if self._engine_type == "paddleocr":
                return self._run_paddleocr(image)
            elif self._engine_type == "easyocr":
                return self._run_easyocr(image)
            else:
                raise ParseError("OCR 引擎未初始化")
        except ParseError:
            raise
        except Exception as e:
            raise ParseError(f"OCR 识别失败: {e}", cause=e) from e

    def _run_paddleocr(self, image: bytes) -> str:
        """调用 PaddleOCR 识别"""
        import numpy as np
        from PIL import Image

        # PaddleOCR 接受 numpy 数组或文件路径，这里转 numpy
        img = Image.open(io.BytesIO(image))
        arr = np.array(img)
        result = self._engine.ocr(arr, cls=True)
        # result 结构：[[ [box, (text, score)], ... ]]
        lines = []
        if result:
            for page in result:
                if not page:
                    continue
                for line in page:
                    # line: [box, (text, score)]
                    try:
                        text = line[1][0]
                        if text:
                            lines.append(text)
                    except (IndexError, TypeError):
                        continue
        return "\n".join(lines)

    def _run_easyocr(self, image: bytes) -> str:
        """调用 EasyOCR 识别"""
        # EasyOCR 的 readtext 接受 numpy 数组或文件路径
        import numpy as np
        from PIL import Image

        img = Image.open(io.BytesIO(image))
        arr = np.array(img)
        result = self._engine.readtext(arr, detail=0)
        # result 为文本列表
        return "\n".join([t for t in result if t])
