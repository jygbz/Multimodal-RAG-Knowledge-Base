"""多模态图片 Embedding 封装模块

基于 open_clip_torch 加载 CLIP-ViT-L-14 模型，
提供图片向量与文本向量（用于跨模态匹配）能力，向量维度 768。
依赖缺失时抛 EmbedError。
"""
import io
from typing import List, Optional

from utils import get_logger, EmbedError

logger = get_logger(__name__)


class ImageEmbedder:
    """多模态图片 Embedding 封装

    使用 open_clip_torch 加载 CLIP-ViT-L-14 模型（懒加载）。
    同时支持图片向量与文本向量（用于跨模态匹配）。
    向量维度由 config.MultimodalEmbeddingConfig.dimension 决定（默认 768）。

    Args:
        model_path: 模型路径或名称（默认取自 config.settings.multimodal_embedding.model_path）
        dimension: 向量维度（默认取自 config.settings.multimodal_embedding.dimension）
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        dimension: Optional[int] = None,
    ) -> None:
        # 延迟读取 config，避免 config 不可用时整体 import 失败
        try:
            from config import settings
            _mm_cfg = settings.multimodal_embedding
        except Exception:
            _mm_cfg = None

        self.model_path = model_path or (
            _mm_cfg.model_path if _mm_cfg
            else "laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K"
        )
        self.dimension = dimension or (
            _mm_cfg.dimension if _mm_cfg else 768
        )

        # 模型与预处理懒加载
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._device = None
        self._model_load_attempted = False

    # ------------------------------------------------------------------
    # 模型懒加载
    # ------------------------------------------------------------------
    def _ensure_model(self):
        """懒加载 open_clip 模型与预处理、tokenizer

        Raises:
            EmbedError: open_clip_torch 未安装或模型加载失败
        """
        if self._model_load_attempted:
            if self._model is None:
                raise EmbedError(
                    "open_clip_torch 未安装或模型加载失败，"
                    "请执行 `pip install open_clip_torch` 后重试"
                )
            return self._model

        self._model_load_attempted = True
        try:
            import open_clip  # type: ignore
            import torch  # type: ignore
            from PIL import Image  # type: ignore
        except ImportError as e:
            logger.error("open_clip_torch 或其依赖未安装: %s", e)
            self._model = None
            raise EmbedError(
                "open_clip_torch 未安装，请执行 "
                "`pip install open_clip_torch torch pillow` 后重试",
                cause=e,
            ) from e

        try:
            # 优先使用 GPU，不可用时回退 CPU
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(
                "正在加载多模态 Embedding 模型: %s（设备: %s）",
                self.model_path, self._device,
            )
            self._model, _, self._preprocess = open_clip.create_model_and_transforms(
                "ViT-L-14",
                pretrained=self.model_path,
                device=self._device,
            )
            self._tokenizer = open_clip.get_tokenizer("ViT-L-14")
            self._model.eval()
            logger.info("多模态 Embedding 模型加载完成，维度=%d", self.dimension)
        except Exception as e:
            logger.error("多模态 Embedding 模型加载失败: %s", e)
            self._model = None
            raise EmbedError(
                f"多模态 Embedding 模型加载失败: {self.model_path} ({e})",
                cause=e,
            ) from e

        return self._model

    # ------------------------------------------------------------------
    # 图片向量化
    # ------------------------------------------------------------------
    def embed_image(self, image: bytes) -> List[float]:
        """对图片二进制进行向量化

        Args:
            image: 图片二进制数据（PNG/JPEG 等）

        Returns:
            长度为 dimension 的浮点列表

        Raises:
            EmbedError: 模型不可用、图片解码失败或向量化失败
        """
        if not image:
            return [0.0] * self.dimension

        model = self._ensure_model()
        try:
            import torch  # type: ignore
            from PIL import Image  # type: ignore
        except ImportError as e:
            raise EmbedError(
                "torch 或 pillow 未安装，无法处理图片",
                cause=e,
            ) from e

        try:
            pil_image = Image.open(io.BytesIO(image)).convert("RGB")
            image_input = self._preprocess(pil_image).unsqueeze(0).to(self._device)
            with torch.no_grad():
                features = model.encode_image(image_input)
                features = features / features.norm(dim=-1, keepdim=True)
            return features[0].cpu().tolist()
        except Exception as e:
            logger.error("图片向量化失败: %s", e)
            raise EmbedError(f"图片向量化失败: {e}", cause=e) from e

    # ------------------------------------------------------------------
    # 文本向量化（用于跨模态匹配）
    # ------------------------------------------------------------------
    def embed_text(self, text: str) -> List[float]:
        """对文本进行 CLIP 文本向量化（用于跨模态匹配）

        与图片向量在同一嵌入空间，可直接计算相似度。

        Args:
            text: 待向量化的文本

        Returns:
            长度为 dimension 的浮点列表

        Raises:
            EmbedError: 模型不可用或向量化失败
        """
        if not text or not text.strip():
            return [0.0] * self.dimension

        model = self._ensure_model()
        try:
            import torch  # type: ignore
        except ImportError as e:
            raise EmbedError(
                "torch 未安装，无法进行文本向量化",
                cause=e,
            ) from e

        try:
            text_input = self._tokenizer([text]).to(self._device)
            with torch.no_grad():
                features = model.encode_text(text_input)
                features = features / features.norm(dim=-1, keepdim=True)
            return features[0].cpu().tolist()
        except Exception as e:
            logger.error("CLIP 文本向量化失败: %s", e)
            raise EmbedError(f"CLIP 文本向量化失败: {e}", cause=e) from e
