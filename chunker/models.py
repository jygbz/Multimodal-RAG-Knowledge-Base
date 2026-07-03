"""分块结果数据结构定义

定义统一的 Chunk 数据结构，作为所有分块器的输出。
Chunk 携带文本/图片向量占位、原文来源、页码、图片索引及关联的 DocUnit 列表，
供下游向量化、入库、检索与溯源使用。
"""
from dataclasses import dataclass, field
from typing import List, Optional

from parser.models import DocUnit


@dataclass
class Chunk:
    """分块结果数据结构

    一个 Chunk 可以是：
      - 纯文本块（image_binary 为 None）
      - 图文绑定块（携带 image_binary 与 image_index）

    Attributes:
        chunk_id: 唯一标识
        text: 文本内容
        text_vector: 文本向量占位（默认 None，后续向量化时填充）
        image_vector: 图片多模态向量占位（默认 None）
        image_binary: 图片二进制（可选）
        source: 原文来源（文件名+路径）
        page_num: 页码
        image_index: 图片索引（可选）
        doc_units: 关联的原始图文单元列表（用于溯源）
        file_id: 所属文件 id
    """
    # 必填字段（无默认值，须在前）
    chunk_id: str
    text: str
    source: str
    page_num: int
    file_id: str
    # 可选字段（带默认值）
    text_vector: Optional[List[float]] = None
    image_vector: Optional[List[float]] = None
    image_binary: Optional[bytes] = None
    image_index: Optional[int] = None
    doc_units: List[DocUnit] = field(default_factory=list)

    def __post_init__(self) -> None:
        """校验必填字段"""
        if not self.chunk_id:
            raise ValueError("chunk_id 不能为空")
        if not isinstance(self.page_num, int) or self.page_num < 1:
            raise ValueError("page_num 必须为大于等于 1 的整数")
        if not self.file_id:
            raise ValueError("file_id 不能为空")

    @property
    def has_image(self) -> bool:
        """是否包含图片二进制"""
        return self.image_binary is not None

    @property
    def is_text_only(self) -> bool:
        """是否为纯文本块（无图片）"""
        return self.image_binary is None
