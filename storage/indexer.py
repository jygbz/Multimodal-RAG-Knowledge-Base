"""入库编排模块

Indexer 类负责将 Chunk 列表编排向量化并写入双库：
  1. 文本调用 TextEmbedder 生成 text_vector
  2. 含图片的 chunk 调用 ImageEmbedder 生成 image_vector
  3. 文本向量 + 元数据入向量库 text collection
  4. 图片向量 + 元数据入向量库 image collection（与文本 chunk 通过 chunk_id 外键关联）
  5. 原文文本入关键词库做 BM25 检索

依赖注入 TextEmbedder、ImageEmbedder、VectorStore、KeywordStore，
便于测试与替换实现。
"""
from typing import List, Optional

from utils import get_logger, EmbedError, StorageError
from chunker.models import Chunk
from embedder.text_embedder import TextEmbedder
from embedder.image_embedder import ImageEmbedder
from storage.vector_store import BaseVectorStore
from storage.keyword_store import BaseKeywordStore

logger = get_logger(__name__)


class Indexer:
    """入库编排器

    通过依赖注入组合 TextEmbedder、ImageEmbedder、VectorStore、KeywordStore，
    将 Chunk 列表向量化后写入双库。

    Args:
        text_embedder: 文本向量化器
        image_embedder: 图片向量化器
        vector_store: 向量库
        keyword_store: 关键词库
        batch_size: 批量向量化时的批大小（默认 32）
    """

    def __init__(
        self,
        text_embedder: TextEmbedder,
        image_embedder: ImageEmbedder,
        vector_store: BaseVectorStore,
        keyword_store: BaseKeywordStore,
        batch_size: int = 32,
    ) -> None:
        self.text_embedder = text_embedder
        self.image_embedder = image_embedder
        self.vector_store = vector_store
        self.keyword_store = keyword_store
        self.batch_size = max(1, batch_size)

    # ------------------------------------------------------------------
    # 入库主流程
    # ------------------------------------------------------------------
    def index(self, chunks: List[Chunk]) -> None:
        """将 chunks 向量化并写入双库

        流程：
          1. 文本批量向量化，填入 chunk.text_vector
          2. 含图片的 chunk 调用图片向量化，填入 chunk.image_vector
          3. 文本向量 + 元数据入向量库 text collection
          4. 图片向量 + 元数据入向量库 image collection
          5. 原文文本入关键词库

        Args:
            chunks: 待入库的 Chunk 列表

        Raises:
            EmbedError: 向量化失败
            StorageError: 入库失败
        """
        if not chunks:
            logger.info("无 chunks 需要入库")
            return

        logger.info("开始入库 %d 个 chunks", len(chunks))

        # 1. 文本批量向量化
        self._embed_texts(chunks)

        # 2. 图片向量化（仅对含图片的 chunk）
        self._embed_images(chunks)

        # 3 & 4. 写入向量库（text + image collection）
        self.vector_store.add(chunks)
        logger.info("向量库写入完成")

        # 5. 写入关键词库
        self.keyword_store.add(chunks)
        logger.info("关键词库写入完成")

        logger.info("入库完成：%d 个 chunks", len(chunks))

    # ------------------------------------------------------------------
    # 文本批量向量化
    # ------------------------------------------------------------------
    def _embed_texts(self, chunks: List[Chunk]) -> None:
        """对 chunks 的文本进行批量向量化，结果填入 chunk.text_vector

        Args:
            chunks: Chunk 列表

        Raises:
            EmbedError: 向量化失败
        """
        # 收集需要向量化的文本（跳过已向量化的）
        pending_indices = [
            i for i, c in enumerate(chunks)
            if c.text_vector is None and c.text
        ]
        if not pending_indices:
            return

        texts = [chunks[i].text for i in pending_indices]
        logger.info("批量文本向量化：%d 条", len(texts))

        # 分批调用 embed_batch，避免单批过大
        for start in range(0, len(texts), self.batch_size):
            end = start + self.batch_size
            batch_texts = texts[start:end]
            batch_indices = pending_indices[start:end]
            try:
                vectors = self.text_embedder.embed_batch(batch_texts)
            except EmbedError:
                raise
            except Exception as e:
                logger.error("文本向量化失败: %s", e)
                raise EmbedError(f"文本向量化失败: {e}", cause=e) from e

            if len(vectors) != len(batch_texts):
                raise EmbedError(
                    f"文本向量化返回数量不匹配：期望 {len(batch_texts)}，实际 {len(vectors)}"
                )
            for idx, vec in zip(batch_indices, vectors):
                chunks[idx].text_vector = vec

    # ------------------------------------------------------------------
    # 图片向量化
    # ------------------------------------------------------------------
    def _embed_images(self, chunks: List[Chunk]) -> None:
        """对含图片的 chunks 进行图片向量化，结果填入 chunk.image_vector

        Args:
            chunks: Chunk 列表

        Raises:
            EmbedError: 向量化失败
        """
        image_chunks = [
            c for c in chunks
            if c.has_image and c.image_vector is None
        ]
        if not image_chunks:
            return

        logger.info("图片向量化：%d 张", len(image_chunks))
        for c in image_chunks:
            try:
                c.image_vector = self.image_embedder.embed_image(c.image_binary)
            except EmbedError:
                raise
            except Exception as e:
                logger.error("图片向量化失败 (chunk_id=%s): %s", c.chunk_id, e)
                raise EmbedError(
                    f"图片向量化失败 (chunk_id={c.chunk_id}): {e}",
                    cause=e,
                ) from e

    # ------------------------------------------------------------------
    # 删除文件
    # ------------------------------------------------------------------
    def delete_file(self, file_id: str) -> None:
        """从双库删除指定文件的所有数据

        Args:
            file_id: 文件唯一标识

        Raises:
            StorageError: 删除失败
        """
        if not file_id:
            return
        logger.info("从双库删除文件: %s", file_id)
        try:
            self.vector_store.delete_by_file(file_id)
        except StorageError:
            raise
        except Exception as e:
            logger.error("向量库删除失败: %s", e)
            raise StorageError(f"向量库删除失败: {e}", cause=e) from e

        try:
            self.keyword_store.delete_by_file(file_id)
        except StorageError:
            raise
        except Exception as e:
            logger.error("关键词库删除失败: %s", e)
            raise StorageError(f"关键词库删除失败: {e}", cause=e) from e

        logger.info("文件删除完成: %s", file_id)
