"""统一图文单元数据结构定义

所有解析器输出的统一数据结构 DocUnit，用于下游分块、向量化等环节。
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DocUnit:
    """文档图文单元：解析器输出的最小结构单元

    一个 DocUnit 可以是：
      - 纯文本片段（如 PDF 某页文字、Word 某段落）
      - 纯图片单元（如独立图片文件）
      - 图文绑定单元（图片 + 其 OCR 文本）

    Attributes:
        file_id: 唯一文件标识（通常为文件路径或哈希）
        page_num: 页码或段落位置（图片文件默认为 1）
        text_content: 纯文本内容
        image_binary: 图片二进制数据（可选）
        image_ocr_text: 图片 OCR 识别文字（默认空字符串）
        source: 文件名 + 路径，用于溯源
        image_index: 图片在文档中的索引（可选，用于图文绑定）
    """
    file_id: str
    page_num: int
    text_content: str
    source: str
    image_binary: Optional[bytes] = None
    image_ocr_text: str = ""
    image_index: Optional[int] = None

    def __post_init__(self) -> None:
        """校验必填字段"""
        if not self.file_id:
            raise ValueError("file_id 不能为空")
        if not isinstance(self.page_num, int) or self.page_num < 1:
            raise ValueError("page_num 必须为大于等于 1 的整数")

    @property
    def has_image(self) -> bool:
        """是否包含图片二进制"""
        return self.image_binary is not None

    @property
    def is_text_only(self) -> bool:
        """是否为纯文本单元（无图片）"""
        return self.image_binary is None
