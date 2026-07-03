"""引用信息提取模块

从检索候选块提取引用信息，生成格式化的引用列表：
  - extract：从候选块提取引用信息（文件名、页码、图片编号、chunk_id）
  - format_citations：格式化为文本引用列表，格式 [1]《xxx.pdf》第3页 图表1
"""
import os
from typing import List

from utils import get_logger

logger = get_logger(__name__)


class CitationExtractor:
    """引用信息提取器

    从检索候选块提取来源信息，生成格式化的引用列表，
    用于在生成回答后附上溯源信息。
    """

    def extract(self, candidates: List[dict], answer: str) -> List[dict]:
        """从候选块提取引用信息

        按候选块顺序编号，提取文件名、页码、图片编号、chunk_id。

        Args:
            candidates: 检索候选块列表，每项含 source、page_num、
                image_index、chunk_id 等字段
            answer: LLM 回答正文（保留参数，便于后续扩展引用校验）

        Returns:
            引用列表，每项含：
              - index: 引用编号（从 1 开始）
              - source: 文件名
              - page_num: 页码
              - image_index: 图片编号（可为 None）
              - chunk_id: 块唯一标识
        """
        citations = []
        for idx, cand in enumerate(candidates, start=1):
            source = self._format_source(cand.get("source"))
            citations.append({
                "index": idx,
                "source": source,
                "page_num": cand.get("page_num"),
                "image_index": cand.get("image_index"),
                "chunk_id": cand.get("chunk_id"),
            })
        return citations

    def format_citations(self, citations: List[dict]) -> str:
        """格式化引用列表为文本

        格式：[1]《xxx.pdf》第3页 图表1（每行一条，无图片则省略图表编号）

        Args:
            citations: 引用列表

        Returns:
            格式化的引用文本；空列表返回空字符串
        """
        if not citations:
            return ""
        lines = []
        for c in citations:
            page_num = c.get("page_num")
            page_str = str(page_num) if page_num is not None else "?"
            line = f"[{c['index']}]《{c['source']}》第{page_str}页"
            if c.get("image_index") is not None:
                line += f" 图表{c['image_index']}"
            lines.append(line)
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 辅助方法
    # ------------------------------------------------------------------
    @staticmethod
    def _format_source(source) -> str:
        """从 source 字段提取文件名

        source 格式为 "文件名|绝对路径"（由 parser.base.make_source 生成），
        提取文件名部分；若无 "|" 则尝试取 basename；空值返回"未知文件"。
        """
        if not source:
            return "未知文件"
        if "|" in source:
            return source.split("|", 1)[0]
        return os.path.basename(source)
