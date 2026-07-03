"""多路检索通道模块

提供三路并行召回的通道封装：
  - BM25Channel: 基于 BaseKeywordStore 的 BM25 关键词检索
  - TextVectorChannel: 基于 TextEmbedder + BaseVectorStore 的文本向量检索
  - ImageVectorChannel: 基于 BaseVectorStore 的多模态图像向量检索

各通道返回统一的候选块字典结构（含 chunk_id、text、score、source、page_num、
file_id、image_index、channel），便于后续合并去重与重排。
"""
from typing import Any, Dict, List

from utils import get_logger, RetrieveError

logger = get_logger(__name__)


class BM25Channel:
    """BM25 关键词检索通道

    使用 BaseKeywordStore 进行 BM25 检索。

    Args:
        keyword_store: 关键词库实例
    """

    def __init__(self, keyword_store) -> None:
        self.keyword_store = keyword_store

    def search(self, query: str, top_k: int = 50) -> List[Dict[str, Any]]:
        """BM25 检索

        Args:
            query: 查询字符串
            top_k: 返回数量

        Returns:
            候选块列表，每项含 chunk_id、text、score、source、page_num、
            file_id、image_index、channel="bm25"

        Raises:
            RetrieveError: 检索失败
        """
        if not query or not query.strip():
            return []
        try:
            hits = self.keyword_store.search(query, top_k=top_k)
        except RetrieveError:
            raise
        except Exception as e:
            logger.error("BM25 通道检索失败: %s", e)
            raise RetrieveError(f"BM25 通道检索失败: {e}", cause=e) from e

        results: List[Dict[str, Any]] = []
        for hit in hits:
            results.append({
                "chunk_id": hit.get("chunk_id"),
                "text": hit.get("text", ""),
                "score": float(hit.get("score", 0.0)),
                "source": hit.get("source"),
                "page_num": hit.get("page_num"),
                "file_id": hit.get("file_id"),
                "image_index": hit.get("image_index"),
                "channel": "bm25",
            })
        logger.debug("BM25 通道召回 %d 条 (query=%s)", len(results), query[:30])
        return results


class TextVectorChannel:
    """文本向量检索通道

    使用 TextEmbedder 将 query 向量化，再调用 BaseVectorStore.search(collection="text")。

    Args:
        text_embedder: 文本向量化器
        vector_store: 向量库实例
    """

    def __init__(self, text_embedder, vector_store) -> None:
        self.text_embedder = text_embedder
        self.vector_store = vector_store

    def search(self, query: str, top_k: int = 50) -> List[Dict[str, Any]]:
        """文本向量检索

        Args:
            query: 查询字符串
            top_k: 返回数量

        Returns:
            候选块列表，每项含 chunk_id、text、score、source、page_num、
            file_id、image_index、channel="text_vector"

        Raises:
            RetrieveError: 向量化或检索失败
        """
        if not query or not query.strip():
            return []

        # 1. query 向量化
        try:
            query_vector = self.text_embedder.embed(query)
        except RetrieveError:
            raise
        except Exception as e:
            logger.error("文本向量通道 query 向量化失败: %s", e)
            raise RetrieveError(
                f"文本向量通道 query 向量化失败: {e}", cause=e,
            ) from e

        # 2. 向量检索
        try:
            hits = self.vector_store.search(
                query_vector, top_k=top_k, collection="text",
            )
        except RetrieveError:
            raise
        except Exception as e:
            logger.error("文本向量通道检索失败: %s", e)
            raise RetrieveError(
                f"文本向量通道检索失败: {e}", cause=e,
            ) from e

        results: List[Dict[str, Any]] = []
        for hit in hits:
            results.append({
                "chunk_id": hit.get("chunk_id"),
                "text": hit.get("text", ""),
                "score": float(hit.get("score", 0.0)),
                "source": hit.get("source"),
                "page_num": hit.get("page_num"),
                "file_id": hit.get("file_id"),
                "image_index": hit.get("image_index"),
                "channel": "text_vector",
            })
        logger.debug("文本向量通道召回 %d 条 (query=%s)", len(results), query[:30])
        return results


class ImageVectorChannel:
    """多模态图像向量检索通道

    直接接收图片向量，调用 BaseVectorStore.search(collection="image")，
    通过外键 chunk_id 关联到对应文本 chunk。

    Args:
        vector_store: 向量库实例
    """

    def __init__(self, vector_store) -> None:
        self.vector_store = vector_store

    def search(self, query_vector: List[float], top_k: int = 50) -> List[Dict[str, Any]]:
        """图像向量检索

        Args:
            query_vector: 图片多模态向量（CLIP 嵌入空间）
            top_k: 返回数量

        Returns:
            候选块列表，每项含 chunk_id、text、score、source、page_num、
            file_id、image_index、channel="image_vector"

        Raises:
            RetrieveError: 检索失败
        """
        if not query_vector:
            return []

        try:
            hits = self.vector_store.search(
                query_vector, top_k=top_k, collection="image",
            )
        except RetrieveError:
            raise
        except Exception as e:
            logger.error("图像向量通道检索失败: %s", e)
            raise RetrieveError(
                f"图像向量通道检索失败: {e}", cause=e,
            ) from e

        results: List[Dict[str, Any]] = []
        for hit in hits:
            results.append({
                "chunk_id": hit.get("chunk_id"),
                "text": hit.get("text", ""),
                "score": float(hit.get("score", 0.0)),
                "source": hit.get("source"),
                "page_num": hit.get("page_num"),
                "file_id": hit.get("file_id"),
                "image_index": hit.get("image_index"),
                "channel": "image_vector",
            })
        logger.debug("图像向量通道召回 %d 条", len(results))
        return results
