"""Rerank 重排模块

Reranker 使用 FlagEmbedding 加载 bge-reranker-v2-large（懒加载），
将 query 与每个候选 chunk 成对输入计算相关性分数，
过滤低分内容（分数低于阈值剔除）并保留 top_k 高质量上下文。
依赖缺失或加载失败时回退到按原分数排序并记录日志。
"""
from typing import Any, Dict, List, Optional

from utils import get_logger, RetrieveError

logger = get_logger(__name__)


class Reranker:
    """Rerank 重排器

    使用 FlagEmbedding 的 FlagReranker 加载 bge-reranker-v2-large（懒加载）。
    依赖缺失或加载失败时回退到按原分数排序。

    Args:
        model_path: 模型路径或名称（默认取自 config.settings.rerank.model_path）
        score_threshold: 低分过滤阈值，低于该值的剔除（默认 0.1）
        use_fp16: 是否使用 fp16 推理（加速，默认 True）
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        score_threshold: float = 0.1,
        use_fp16: bool = True,
    ) -> None:
        try:
            from config import settings
            self.model_path = model_path or settings.rerank.model_path
        except Exception:
            self.model_path = model_path or "BAAI/bge-reranker-v2-large"
        self.score_threshold = score_threshold
        self.use_fp16 = use_fp16
        # 模型懒加载
        self._model = None
        self._model_load_attempted = False
        self._fallback_mode = False

    # ------------------------------------------------------------------
    # 模型懒加载
    # ------------------------------------------------------------------
    def _ensure_model(self):
        """懒加载 FlagReranker 模型

        Returns:
            FlagReranker 实例；依赖缺失或加载失败时返回 None 并进入回退模式
        """
        if self._model_load_attempted:
            return self._model

        self._model_load_attempted = True
        try:
            from FlagEmbedding import FlagReranker  # type: ignore
        except ImportError as e:
            logger.warning(
                "FlagEmbedding 未安装，Reranker 将回退到按原分数排序: %s", e,
            )
            self._model = None
            self._fallback_mode = True
            return None

        try:
            logger.info("正在加载 Rerank 模型: %s", self.model_path)
            self._model = FlagReranker(self.model_path, use_fp16=self.use_fp16)
            logger.info("Rerank 模型加载完成")
        except Exception as e:
            logger.warning(
                "Rerank 模型加载失败，回退到按原分数排序: %s", e,
            )
            self._model = None
            self._fallback_mode = True
        return self._model

    # ------------------------------------------------------------------
    # 重排主流程
    # ------------------------------------------------------------------
    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """对候选块做 Rerank 重排

        Args:
            query: 原始查询（用于与候选成对计算相关性）
            candidates: 候选块列表（含 chunk_id、text、score 等）
            top_k: 重排后返回数量（默认 10）

        Returns:
            重排后的候选块列表，每项含 chunk_id、text、source、page_num、
            image_index、score（重排分数）、channel；按分数降序取 top_k。
            回退模式下 score 为原候选分数。

        Raises:
            RetrieveError: 重排过程发生未预期异常
        """
        if not candidates:
            return []

        # 空 query 时无法做交叉编码，回退到按原分数排序
        if not query or not query.strip():
            logger.warning("空 query，跳过 Rerank，按原分数返回")
            return self._fallback_sort(candidates, top_k)

        model = self._ensure_model()

        # 回退模式：按原分数排序
        if model is None:
            return self._fallback_sort(candidates, top_k)

        # 构造成对输入 [query, candidate_text]，跳过无文本的候选
        pairs: List[List[str]] = []
        valid_indices: List[int] = []
        for i, c in enumerate(candidates):
            text = (c.get("text") or "").strip()
            if not text:
                continue
            pairs.append([query, text])
            valid_indices.append(i)

        if not pairs:
            logger.warning("候选块均无有效文本，按原分数返回")
            return self._fallback_sort(candidates, top_k)

        try:
            scores = model.compute_score(pairs, normalize=True)
        except Exception as e:
            logger.warning(
                "Rerank 计分失败，回退到按原分数排序: %s", e,
            )
            return self._fallback_sort(candidates, top_k)

        # compute_score 单对输入返回 float，多对返回 list，统一为 list
        if isinstance(scores, (int, float)):
            scores = [float(scores)]
        else:
            scores = [float(s) for s in scores]

        # 写回重排分数并过滤低分
        reranked: List[Dict[str, Any]] = []
        for idx, score in zip(valid_indices, scores):
            c = dict(candidates[idx])  # 浅拷贝，避免修改原候选
            c["score"] = score
            c["rerank_score"] = score
            if score < self.score_threshold:
                continue
            reranked.append(c)

        # 按重排分数降序，取 top_k
        reranked.sort(key=lambda x: x["score"], reverse=True)
        if top_k > 0:
            reranked = reranked[:top_k]

        logger.info(
            "Rerank 完成：输入 %d 条，输出 %d 条", len(candidates), len(reranked),
        )
        return reranked

    # ------------------------------------------------------------------
    # 回退排序
    # ------------------------------------------------------------------
    def _fallback_sort(
        self,
        candidates: List[Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """回退模式：按原分数降序排序取 top_k

        Args:
            candidates: 候选块列表
            top_k: 返回数量

        Returns:
            排序后的候选块列表（浅拷贝）
        """
        if not self._fallback_mode:
            self._fallback_mode = True
            logger.warning("Reranker 进入回退模式：按原分数排序")

        sorted_list = sorted(
            candidates,
            key=lambda x: x.get("score", 0.0),
            reverse=True,
        )
        if top_k > 0:
            sorted_list = sorted_list[:top_k]
        return [dict(c) for c in sorted_list]
