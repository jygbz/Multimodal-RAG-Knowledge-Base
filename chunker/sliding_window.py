"""固定滑动窗口分块器

按 token 数量进行固定大小滑动窗口分块，支持重叠。
token 计数优先使用 tiktoken；不可用时回退到字符数近似。
"""
import uuid
from typing import List, Optional

from utils import get_logger, ChunkError
from chunker.models import Chunk

logger = get_logger(__name__)


class SlidingWindowChunker:
    """固定滑动窗口分块器

    按 chunk_size 切分文本，相邻块之间有 chunk_overlap 的重叠。
    token 不可用时回退到字符计数。

    Args:
        chunk_size: 单块 token 数（默认 512，取自 config.RetrieveConfig）
        chunk_overlap: 相邻块重叠 token 数（默认 100）
    """

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 100) -> None:
        if chunk_size <= 0:
            raise ChunkError("chunk_size 必须大于 0")
        if chunk_overlap < 0:
            raise ChunkError("chunk_overlap 不能为负数")
        if chunk_overlap >= chunk_size:
            raise ChunkError("chunk_overlap 必须小于 chunk_size，否则无法滑动")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # tiktoken 编码器（懒加载）
        self._tokenizer = None
        self._tokenizer_attempted = False

    def _get_tokenizer(self):
        """懒加载 tiktoken 编码器，不可用时返回 None（回退到字符计数）"""
        if self._tokenizer_attempted:
            return self._tokenizer
        self._tokenizer_attempted = True
        try:
            import tiktoken  # type: ignore
            self._tokenizer = tiktoken.get_encoding("cl100k_base")
            logger.info("tiktoken 已加载，使用 token 计数进行滑动窗口分块")
        except Exception as e:
            logger.info("tiktoken 不可用（%s），回退到字符计数分块", e)
            self._tokenizer = None
        return self._tokenizer

    def _encode(self, text: str) -> List:
        """将文本编码为 token 序列（tiktoken 不可用时回退为字符列表）"""
        tok = self._get_tokenizer()
        if tok is not None:
            return tok.encode(text)
        # 字符近似：每个字符视为一个 token
        return list(text)

    def _decode(self, tokens: List) -> str:
        """将 token 序列解码为文本"""
        tok = self._get_tokenizer()
        if tok is not None:
            return tok.decode(tokens)
        return "".join(tokens)

    def chunk(
        self,
        text: str,
        source: str,
        file_id: str,
        page_num: int,
    ) -> List[Chunk]:
        """对纯文本进行滑动窗口分块

        Args:
            text: 待分块文本
            source: 原文来源（文件名+路径）
            file_id: 所属文件 id
            page_num: 页码

        Returns:
            Chunk 列表，每个 chunk 携带 source、file_id、page_num

        Raises:
            ChunkError: 分块参数异常
        """
        if not text or not text.strip():
            return []

        tokens = self._encode(text)
        if not tokens:
            return []

        n = len(tokens)
        step = self.chunk_size - self.chunk_overlap
        if step <= 0:
            raise ChunkError("step (chunk_size - chunk_overlap) 必须大于 0")

        chunks: List[Chunk] = []
        idx = 0
        while idx < n:
            end = min(idx + self.chunk_size, n)
            piece = self._decode(tokens[idx:end])
            chunks.append(
                Chunk(
                    chunk_id=str(uuid.uuid4()),
                    text=piece,
                    source=source,
                    page_num=page_num,
                    file_id=file_id,
                )
            )
            if end >= n:
                break
            idx += step

        logger.debug(
            "滑动窗口分块完成：文本长度 %d token，生成 %d 个块",
            n, len(chunks),
        )
        return chunks
