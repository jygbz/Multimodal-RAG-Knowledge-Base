"""文本 Embedding 封装模块

基于 sentence-transformers 加载 bge-large-zh-v1.5 模型，
提供单条与批量文本向量化能力，向量维度 1024。
依赖缺失时抛 EmbedError 提示需安装 sentence-transformers。
"""
from typing import List, Optional

from utils import get_logger, EmbedError

logger = get_logger(__name__)


class TextEmbedder:
    """文本 Embedding 封装

    使用 sentence-transformers 加载 bge-large-zh-v1.5 模型（懒加载）。
    向量维度由 config.TextEmbeddingConfig.dimension 决定（默认 1024）。

    Args:
        model_path: 模型路径或名称（默认取自 config.settings.text_embedding.model_path）
        dimension: 向量维度（默认取自 config.settings.text_embedding.dimension）
        normalize_embeddings: 是否对向量做 L2 归一化
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        dimension: Optional[int] = None,
        normalize_embeddings: Optional[bool] = None,
    ) -> None:
        # 延迟读取 config，避免 config 不可用时整体 import 失败
        try:
            from config import settings
            _text_cfg = settings.text_embedding
        except Exception:
            _text_cfg = None

        self.model_path = model_path or (
            _text_cfg.model_path if _text_cfg else "BAAI/bge-large-zh-v1.5"
        )
        self.dimension = dimension or (
            _text_cfg.dimension if _text_cfg else 1024
        )
        self.normalize_embeddings = (
            normalize_embeddings
            if normalize_embeddings is not None
            else (_text_cfg.normalize_embeddings if _text_cfg else True)
        )

        # 模型懒加载
        self._model = None
        self._model_load_attempted = False

    # ------------------------------------------------------------------
    # 模型懒加载
    # ------------------------------------------------------------------
    def _ensure_model(self):
        """懒加载 sentence-transformers 模型

        Raises:
            EmbedError: sentence-transformers 未安装或模型加载失败
        """
        if self._model_load_attempted:
            if self._model is None:
                raise EmbedError(
                    "sentence-transformers 未安装或模型加载失败，"
                    "请执行 `pip install sentence-transformers` 后重试"
                )
            return self._model

        self._model_load_attempted = True
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as e:
            logger.error("sentence-transformers 未安装: %s", e)
            self._model = None
            raise EmbedError(
                "sentence-transformers 未安装，请执行 "
                "`pip install sentence-transformers` 后重试",
                cause=e,
            ) from e

        try:
            logger.info("正在加载文本 Embedding 模型: %s", self.model_path)
            self._model = SentenceTransformer(self.model_path)
            logger.info("文本 Embedding 模型加载完成，维度=%d", self.dimension)
        except Exception as e:
            logger.error("文本 Embedding 模型加载失败: %s", e)
            self._model = None
            raise EmbedError(
                f"文本 Embedding 模型加载失败: {self.model_path} ({e})",
                cause=e,
            ) from e

        return self._model

    # ------------------------------------------------------------------
    # 单条文本向量化
    # ------------------------------------------------------------------
    def embed(self, text: str) -> List[float]:
        """对单条文本进行向量化

        Args:
            text: 待向量化的文本

        Returns:
            长度为 dimension 的浮点列表

        Raises:
            EmbedError: 模型不可用或向量化失败
        """
        if not text or not text.strip():
            # 空文本返回零向量，避免下游处理空输入时崩溃
            return [0.0] * self.dimension

        model = self._ensure_model()
        try:
            vec = model.encode(
                text,
                normalize_embeddings=self.normalize_embeddings,
            )
            return vec.tolist()
        except Exception as e:
            logger.error("文本向量化失败: %s", e)
            raise EmbedError(f"文本向量化失败: {e}", cause=e) from e

    # ------------------------------------------------------------------
    # 批量文本向量化
    # ------------------------------------------------------------------
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """对批量文本进行向量化

        Args:
            texts: 待向量化的文本列表

        Returns:
            与 texts 等长的向量列表

        Raises:
            EmbedError: 模型不可用或向量化失败
        """
        if not texts:
            return []

        model = self._ensure_model()
        # 空字符串占位，避免下游模型对空输入报错
        safe_texts = [t if t and t.strip() else " " for t in texts]
        try:
            vecs = model.encode(
                safe_texts,
                normalize_embeddings=self.normalize_embeddings,
                batch_size=32,
            )
            return [v.tolist() for v in vecs]
        except Exception as e:
            logger.error("批量文本向量化失败: %s", e)
            raise EmbedError(f"批量文本向量化失败: {e}", cause=e) from e
