"""解析器抽象基类

定义所有解析器的统一接口 BaseParser，子类需实现 parse 方法。
"""
import os
from abc import ABC, abstractmethod
from typing import List

from utils import get_logger, ParseError
from parser.models import DocUnit


logger = get_logger(__name__)


class BaseParser(ABC):
    """解析器抽象基类

    所有具体解析器（PDF/Word/Image 等）需继承本类并实现 parse 方法。
    提供通用的文件存在性校验与 file_id 生成工具方法。
    """

    # 子类可覆盖：支持的文件扩展名（小写，含点，如 ".pdf"）
    supported_extensions: List[str] = []

    @abstractmethod
    def parse(self, file_path: str) -> List[DocUnit]:
        """解析文件，返回 DocUnit 列表

        Args:
            file_path: 文件绝对路径

        Returns:
            DocUnit 列表

        Raises:
            ParseError: 解析失败时抛出
        """
        raise NotImplementedError

    @staticmethod
    def validate_file(file_path: str) -> None:
        """校验文件是否存在且可读

        Args:
            file_path: 文件路径

        Raises:
            ParseError: 文件不存在或不可读
        """
        if not file_path or not os.path.exists(file_path):
            raise ParseError(f"文件不存在: {file_path}")
        if not os.path.isfile(file_path):
            raise ParseError(f"路径不是文件: {file_path}")
        if not os.access(file_path, os.R_OK):
            raise ParseError(f"文件不可读: {file_path}")

    @staticmethod
    def make_file_id(file_path: str) -> str:
        """生成文件唯一标识

        当前实现使用绝对路径作为 file_id，便于溯源。
        后续可替换为文件内容哈希以支持去重。

        Args:
            file_path: 文件路径

        Returns:
            file_id 字符串
        """
        return os.path.abspath(file_path)

    @staticmethod
    def make_source(file_path: str) -> str:
        """生成 source 字段（文件名 + 路径）

        Args:
            file_path: 文件路径

        Returns:
            "文件名|绝对路径" 形式的字符串
        """
        return f"{os.path.basename(file_path)}|{os.path.abspath(file_path)}"
