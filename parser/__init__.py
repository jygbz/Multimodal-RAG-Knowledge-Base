"""多模态文件解析模块

提供统一的解析器工厂入口：
  - get_parser(file_path): 根据扩展名返回对应解析器实例
  - parse_file(file_path): 统一调用入口，返回 DocUnit 列表
"""
import os
from typing import List, Optional

from utils import get_logger, ParseError
from parser.models import DocUnit
from parser.base import BaseParser


logger = get_logger(__name__)


# 扩展名到解析器类的映射（延迟导入以避免依赖缺失时整体 import 失败）
_EXTENSION_TO_PARSER_MODULE = {
    ".pdf": ("parser.pdf_parser", "PDFParser"),
    ".docx": ("parser.word_parser", "WordParser"),
    ".png": ("parser.image_parser", "ImageParser"),
    ".jpg": ("parser.image_parser", "ImageParser"),
    ".jpeg": ("parser.image_parser", "ImageParser"),
}


def get_parser(file_path: str) -> BaseParser:
    """根据文件扩展名返回对应解析器实例

    Args:
        file_path: 文件路径（仅用于判断扩展名）

    Returns:
        对应的 BaseParser 子类实例

    Raises:
        ParseError: 不支持的扩展名或解析器依赖不可用
    """
    if not file_path:
        raise ParseError("文件路径为空")

    ext = os.path.splitext(file_path)[1].lower()
    if ext not in _EXTENSION_TO_PARSER_MODULE:
        raise ParseError(
            f"不支持的文件格式: {ext}，"
            f"支持的格式: {sorted(_EXTENSION_TO_PARSER_MODULE.keys())}"
        )

    module_path, class_name = _EXTENSION_TO_PARSER_MODULE[ext]
    try:
        import importlib
        module = importlib.import_module(module_path)
        parser_cls = getattr(module, class_name)
        return parser_cls()
    except ParseError:
        raise
    except Exception as e:
        raise ParseError(f"解析器加载失败: {module_path}.{class_name} ({e})", cause=e) from e


def parse_file(file_path: str) -> List[DocUnit]:
    """统一文件解析入口

    根据扩展名自动选择解析器并调用其 parse 方法。

    Args:
        file_path: 文件路径

    Returns:
        DocUnit 列表

    Raises:
        ParseError: 解析失败
    """
    parser = get_parser(file_path)
    logger.info("开始解析文件: %s（解析器: %s）", file_path, parser.__class__.__name__)
    return parser.parse(file_path)


__all__ = ["DocUnit", "BaseParser", "get_parser", "parse_file"]
