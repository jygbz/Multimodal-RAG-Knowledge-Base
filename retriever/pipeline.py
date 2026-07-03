"""检索流水线编排模块

RetrievalPipeline 编排三路并行召回 + 合并去重 + Rerank 重排：
  1. 对每条 text_query 并行执行 BM25 + 文本向量检索
  2. 若有 image_vector，执行图像向量检索
  3. 合并去重取 top_k_recall 候选
  4. 用原 query（text_queries[0]）对候选做 Rerank，取 top_k_rerank
  5. 返回最终候选块列表（统一结构）

依赖注入各 channel、merger、reranker，便于测试与替换实现。
三路召回使用 ThreadPoolExecutor 并行执行，单通道失败不影响其他通道。
"""
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from utils import get_logger, RetrieveError
from retriever.channels import BM25Channel, TextVectorChannel, ImageVectorChannel
from retriever.merger import ResultMerger
from retriever.reranker import Reranker

logger = get_logger(__name__)


class RetrievalPipeline:
    """检索流水线编排器

    通过依赖注入组合三路检索通道、合并器与重排器。

    Args:
        bm25_channel: BM25 检索通道
        text_vector_channel: 文本向量检索通道
        image_vector_channel: 图像向量检索通道
        merger: 结果合并器
        reranker: Rerank 重排器
        max_workers: 并行召回线程数（默认 3）
    """

    def __init__(
        self,
        bm25_channel: BM25Channel,
        text_vector_channel: TextVectorChannel,
        image_vector_channel: ImageVectorChannel,
        merger: ResultMerger,
        reranker: Reranker,
        max_workers: int = 3,
    ) -> None:
        self.bm25_channel = bm25_channel
        self.text_vector_channel = text_vector_channel
        self.image_vector_channel = image_vector_channel
        self.merger = merger
        self.reranker = reranker
        self.max_workers = max(1, max_workers)

    # ------------------------------------------------------------------
    # 检索主流程
    # ------------------------------------------------------------------
    def retrieve(
        self,
        text_queries: List[str],
        image_vector: Optional[List[float]] = None,
        top_k_recall: int = 50,
        top_k_rerank: int = 10,
    ) -> List[Dict[str, Any]]:
        """三路并行召回 + 合并去重 + Rerank 重排

        Args:
            text_queries: 文本查询列表（改写后的多路查询）
            image_vector: 可选的图片多模态向量
            top_k_recall: 召回阶段合并后保留数量
            top_k_rerank: Rerank 后返回数量

        Returns:
            最终候选块列表，每项含 chunk_id、text、source、page_num、
            image_index、score、channel

        Raises:
            RetrieveError: text_queries 与 image_vector 同时为空，或检索流程异常
        """
        if not text_queries and not image_vector:
            raise RetrieveError("text_queries 与 image_vector 不能同时为空")

        # 原始 query 用于 Rerank（取首条文本查询）
        primary_query = text_queries[0] if text_queries else ""

        logger.info(
            "开始检索：text_queries=%d 条，image_vector=%s，top_k_recall=%d，top_k_rerank=%d",
            len(text_queries), bool(image_vector), top_k_recall, top_k_rerank,
        )

        # 1. 三路并行召回
        results_list = self._parallel_recall(
            text_queries, image_vector, top_k_recall,
        )

        # 2. 合并去重
        try:
            candidates = self.merger.merge(results_list, top_k=top_k_recall)
        except Exception as e:
            logger.error("结果合并失败: %s", e)
            raise RetrieveError(f"结果合并失败: {e}", cause=e) from e

        logger.info("合并去重后候选数: %d", len(candidates))

        if not candidates:
            logger.info("无候选结果，返回空列表")
            return []

        # 3. Rerank 重排
        try:
            final = self.reranker.rerank(
                primary_query, candidates, top_k=top_k_rerank,
            )
        except RetrieveError:
            raise
        except Exception as e:
            logger.error("Rerank 失败: %s", e)
            raise RetrieveError(f"Rerank 失败: {e}", cause=e) from e

        # 4. 统一返回结构
        normalized = [self._normalize_output(c) for c in final]
        logger.info("检索完成，最终返回 %d 条", len(normalized))
        return normalized

    # ------------------------------------------------------------------
    # 三路并行召回
    # ------------------------------------------------------------------
    def _parallel_recall(
        self,
        text_queries: List[str],
        image_vector: Optional[List[float]],
        top_k: int,
    ) -> List[List[Dict[str, Any]]]:
        """并行执行三路召回

        对每条 text_query 执行 BM25 + 文本向量检索，
        若有 image_vector 执行图像向量检索。
        单通道失败（RetrieveError 或其他异常）跳过，不影响其他通道。

        Args:
            text_queries: 文本查询列表
            image_vector: 可选图片向量
            top_k: 每路召回数量

        Returns:
            各路召回结果列表（失败的通道不包含在内）
        """
        tasks = []  # [(callable, args), ...]

        # 文本两路：对每条 query 都执行 BM25 与文本向量检索
        for q in text_queries:
            if q and q.strip():
                tasks.append((self.bm25_channel.search, (q, top_k)))
                tasks.append((self.text_vector_channel.search, (q, top_k)))

        # 图像向量一路
        if image_vector:
            tasks.append((self.image_vector_channel.search, (image_vector, top_k)))

        if not tasks:
            return []

        results_list: List[List[Dict[str, Any]]] = []

        # 单任务直接执行，避免线程开销
        if len(tasks) == 1:
            fn, args = tasks[0]
            try:
                results_list.append(fn(*args))
            except RetrieveError as e:
                logger.warning("召回通道失败，跳过: %s", e)
            except Exception as e:
                logger.warning("召回通道异常，跳过: %s", e)
            return results_list

        # 多任务并行执行
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(fn, *args): fn for fn, args in tasks}
            for future in futures:
                try:
                    results_list.append(future.result())
                except RetrieveError as e:
                    logger.warning("召回通道失败，跳过: %s", e)
                except Exception as e:
                    logger.warning("召回通道异常，跳过: %s", e)

        return results_list

    # ------------------------------------------------------------------
    # 输出结构归一化
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_output(candidate: Dict[str, Any]) -> Dict[str, Any]:
        """归一化最终输出结构，确保含必要字段"""
        return {
            "chunk_id": candidate.get("chunk_id"),
            "text": candidate.get("text", ""),
            "source": candidate.get("source"),
            "page_num": candidate.get("page_num"),
            "image_index": candidate.get("image_index"),
            "score": candidate.get("score", 0.0),
            "channel": candidate.get("channel", ""),
        }
