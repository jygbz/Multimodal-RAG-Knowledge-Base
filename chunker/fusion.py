"""图文融合分块器（核心）

实现图文绑定分块策略，保证图文不割裂：
  1. 图片紧邻段落：将图片 OCR 文本 + 前后段落文字合并为一个 chunk
  2. 独立图表（图片无相邻文字）：整张图表单独作为图文 chunk，不拆分
文本部分（不与图片相邻）用滑动窗口或语义分块进一步切分（可组合）。
"""
import uuid
from typing import List, Optional

from utils import get_logger, ChunkError
from parser.models import DocUnit
from chunker.models import Chunk
from chunker.sliding_window import SlidingWindowChunker

logger = get_logger(__name__)


class MultimodalFusionChunker:
    """图文融合分块器

    输入为已按 page_num/image_index 排序的 DocUnit 列表，
    输出 Chunk 列表，每个图文 chunk 携带 image_binary、image_index。

    Args:
        text_chunker: 用于切分纯文本部分的子分块器；
                      为 None 时使用默认的 SlidingWindowChunker
        chunk_size: 默认子分块器的块大小
        chunk_overlap: 默认子分块器的重叠
    """

    def __init__(
        self,
        text_chunker: Optional[object] = None,
        chunk_size: int = 512,
        chunk_overlap: int = 100,
    ) -> None:
        # 允许注入任意具有 chunk(text, source, file_id, page_num) -> List[Chunk] 的分块器
        self._text_chunker = text_chunker or SlidingWindowChunker(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        )

    def chunk(self, doc_units: List[DocUnit]) -> List[Chunk]:
        """对 DocUnit 列表进行图文融合分块

        Args:
            doc_units: 已排序的文档图文单元列表

        Returns:
            Chunk 列表，图文 chunk 携带 image_binary 与 image_index

        Raises:
            ChunkError: 输入异常
        """
        if doc_units is None:
            raise ChunkError("doc_units 不能为 None")
        if not doc_units:
            return []

        chunks: List[Chunk] = []
        n = len(doc_units)
        # 累积的纯文本单元（待批量切分）；其中的单元尚未被消费，
        # 仍可与紧随其后的图片融合，故不使用 used 标记
        text_run: List[DocUnit] = []

        def flush_text_run() -> None:
            """将累积的纯文本单元用子分块器切分后追加到 chunks"""
            if not text_run:
                return
            chunks.extend(self._split_text_units(list(text_run)))
            text_run.clear()

        i = 0
        while i < n:
            unit = doc_units[i]

            if not unit.has_image:
                # 纯文本单元：先累积，待遇到图片或末尾时统一切分
                text_run.append(unit)
                i += 1
                continue

            # ---- 图片单元 ----
            prev_idx = i - 1
            next_idx = i + 1
            # 前一段相邻文本：必须是文本单元，且尚未被消费（仍在 text_run 末尾）
            prev_is_text = (
                prev_idx >= 0
                and doc_units[prev_idx].is_text_only
                and bool(text_run)
                and text_run[-1] is doc_units[prev_idx]
            )
            # 后一段相邻文本：必须是文本单元（尚未处理）
            next_is_text = (
                next_idx < n
                and doc_units[next_idx].is_text_only
            )

            if prev_is_text or next_is_text:
                # 规则 1：图片紧邻段落 -> 合并为一个图文 chunk
                fusion_units: List[DocUnit] = []
                if prev_is_text:
                    # 取出相邻前文用于融合
                    fusion_units.append(text_run.pop())
                fusion_units.append(unit)
                if next_is_text:
                    fusion_units.append(doc_units[next_idx])
                # 先输出此前累积的非相邻文本，保证顺序
                flush_text_run()
                chunks.append(self._make_fusion_chunk(fusion_units, unit))
                # 跳过已消费的下一单元
                i = next_idx + 1 if next_is_text else i + 1
            else:
                # 规则 2：独立图表（无相邻文字）-> 单独成块，不拆分
                flush_text_run()
                chunks.append(self._make_standalone_image_chunk(unit))
                i += 1

        # 处理末尾剩余的纯文本
        flush_text_run()

        logger.info(
            "图文融合分块完成：%d 个 DocUnit -> %d 个 Chunk（含图 %d 个）",
            n, len(chunks), sum(1 for c in chunks if c.has_image),
        )
        return chunks

    def _split_text_units(self, units: List[DocUnit]) -> List[Chunk]:
        """将一组纯文本 DocUnit 拼接后用子分块器切分

        每个 chunk 关联全部 units 用于溯源，元信息取首个 unit。
        """
        if not units:
            return []
        full_text = "\n".join(u.text_content for u in units if u.text_content)
        if not full_text.strip():
            return []
        first = units[0]
        sub_chunks = self._text_chunker.chunk(
            text=full_text,
            source=first.source,
            file_id=first.file_id,
            page_num=first.page_num,
        )
        # 关联原始图文单元用于溯源
        for c in sub_chunks:
            c.doc_units = list(units)
        return sub_chunks

    def _make_fusion_chunk(
        self, units: List[DocUnit], image_unit: DocUnit,
    ) -> Chunk:
        """构造图文融合 chunk：图片 OCR 文本 + 前后段落文字"""
        parts: List[str] = []
        for u in units:
            if u is image_unit:
                # 图片单元：优先使用 OCR 文本
                if u.image_ocr_text:
                    parts.append(u.image_ocr_text)
                # 若 text_content 有意义（非占位符）也加入
                if u.text_content and u.text_content.strip() not in ("[图片]", "[内嵌图片]"):
                    parts.append(u.text_content)
            else:
                if u.text_content:
                    parts.append(u.text_content)
        text = "\n".join(parts)
        return Chunk(
            chunk_id=str(uuid.uuid4()),
            text=text,
            source=image_unit.source,
            page_num=image_unit.page_num,
            file_id=image_unit.file_id,
            image_binary=image_unit.image_binary,
            image_index=image_unit.image_index,
            doc_units=list(units),
        )

    def _make_standalone_image_chunk(self, unit: DocUnit) -> Chunk:
        """构造独立图表 chunk：整张图单独成块，不拆分"""
        text = unit.image_ocr_text or unit.text_content or "[图片]"
        return Chunk(
            chunk_id=str(uuid.uuid4()),
            text=text,
            source=unit.source,
            page_num=unit.page_num,
            file_id=unit.file_id,
            image_binary=unit.image_binary,
            image_index=unit.image_index,
            doc_units=[unit],
        )
