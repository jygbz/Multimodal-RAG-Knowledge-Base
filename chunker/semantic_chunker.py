"""语义分块器

使用 Embedding 计算相邻段落相似度，在语义断层处切分。
Embedding 模型懒加载（sentence-transformers 加载 bge-large-zh-v1.5）；
依赖不可用时优雅回退到滑动窗口分块并记录日志。
"""
import uuid
from typing import List, Optional

from utils import get_logger, ChunkError
from parser.models import DocUnit
from chunker.models import Chunk
from chunker.sliding_window import SlidingWindowChunker

logger = get_logger(__name__)


class SemanticChunker:
    """语义分块器

    对每个 DocUnit 的文本计算 Embedding，计算相邻段落的余弦相似度，
    当相似度低于阈值时切分，将连续的语义相关段落合并为一个 Chunk。

    Args:
        similarity_threshold: 相似度阈值，低于该值时切分（默认 0.5）
        chunk_size: 回退滑动窗口时的块大小
        chunk_overlap: 回退滑动窗口时的重叠
        model_path: Embedding 模型路径（默认 bge-large-zh-v1.5）
    """

    def __init__(
        self,
        similarity_threshold: float = 0.5,
        chunk_size: int = 512,
        chunk_overlap: int = 100,
        model_path: Optional[str] = None,
    ) -> None:
        if not -1.0 <= similarity_threshold <= 1.0:
            raise ChunkError("similarity_threshold 应在 [-1, 1] 范围内")
        self.similarity_threshold = similarity_threshold
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model_path = model_path or "BAAI/bge-large-zh-v1.5"
        # Embedding 模型（懒加载）
        self._model = None
        self._model_load_attempted = False

    def _load_model(self):
        """懒加载 sentence-transformers 模型，失败时返回 None"""
        if self._model_load_attempted:
            return self._model
        self._model_load_attempted = True
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            self._model = SentenceTransformer(self.model_path)
            logger.info("语义分块 Embedding 模型加载成功: %s", self.model_path)
        except Exception as e:
            logger.warning(
                "Embedding 模型加载失败（%s），将回退到滑动窗口分块", e,
            )
            self._model = None
        return self._model

    def _embed(self, texts: List[str]):
        """计算文本列表的 Embedding（已归一化），失败返回 None"""
        model = self._load_model()
        if model is None:
            return None
        try:
            import numpy as np  # type: ignore
            embs = model.encode(texts, normalize_embeddings=True)
            return np.asarray(embs)
        except Exception as e:
            logger.warning("Embedding 计算失败（%s），将回退到滑动窗口分块", e)
            return None

    def _fallback_to_sliding(self, doc_units: List[DocUnit]) -> List[Chunk]:
        """回退到滑动窗口分块：将所有文本拼接后用滑动窗口切分"""
        logger.info("语义分块不可用，回退到滑动窗口分块")
        text_units = [u for u in doc_units if u.text_content and u.text_content.strip()]
        if not text_units:
            return []
        full_text = "\n".join(u.text_content for u in text_units)
        first = text_units[0]
        chunker = SlidingWindowChunker(self.chunk_size, self.chunk_overlap)
        sub_chunks = chunker.chunk(
            text=full_text,
            source=first.source,
            file_id=first.file_id,
            page_num=first.page_num,
        )
        # 关联全部文本单元用于溯源
        for c in sub_chunks:
            c.doc_units = list(text_units)
        return sub_chunks

    def chunk(self, doc_units: List[DocUnit]) -> List[Chunk]:
        """对 DocUnit 列表进行语义分块

        Args:
            doc_units: 文档图文单元列表

        Returns:
            Chunk 列表；Embedding 不可用时回退到滑动窗口分块
        """
        if not doc_units:
            return []

        # 仅对含有效文本的单元进行语义切分
        text_units = [u for u in doc_units if u.text_content and u.text_content.strip()]
        if not text_units:
            return []

        texts = [u.text_content for u in text_units]
        embs = self._embed(texts)
        if embs is None:
            return self._fallback_to_sliding(doc_units)

        # 计算相邻段落余弦相似度（Embedding 已归一化，点积即余弦相似度）
        try:
            import numpy as np  # type: ignore
        except ImportError:
            logger.warning("numpy 不可用，回退到滑动窗口分块")
            return self._fallback_to_sliding(doc_units)

        n = len(texts)
        if n == 1:
            # 只有一段，直接作为一个 chunk
            unit = text_units[0]
            return [
                Chunk(
                    chunk_id=str(uuid.uuid4()),
                    text=unit.text_content,
                    source=unit.source,
                    page_num=unit.page_num,
                    file_id=unit.file_id,
                    doc_units=[unit],
                )
            ]

        sims = [float(np.dot(embs[i], embs[i + 1])) for i in range(n - 1)]

        # 在相似度低于阈值处切分，连续段落合并
        groups: List[List[DocUnit]] = []
        current: List[DocUnit] = [text_units[0]]
        for i, sim in enumerate(sims):
            if sim < self.similarity_threshold:
                # 语义断层，切分
                groups.append(current)
                current = [text_units[i + 1]]
            else:
                current.append(text_units[i + 1])
        groups.append(current)

        # 每个 group 生成一个 Chunk
        chunks: List[Chunk] = []
        for group in groups:
            full_text = "\n".join(u.text_content for u in group)
            first = group[0]
            chunks.append(
                Chunk(
                    chunk_id=str(uuid.uuid4()),
                    text=full_text,
                    source=first.source,
                    page_num=first.page_num,
                    file_id=first.file_id,
                    doc_units=list(group),
                )
            )

        logger.info(
            "语义分块完成：%d 个段落 -> %d 个块（阈值 %.2f）",
            n, len(chunks), self.similarity_threshold,
        )
        return chunks
