"""智能分块模块

提供统一的分块器工厂入口：
  - get_chunker(strategy): 根据策略名返回分块器实例
  - Chunk: 分块结果数据结构
  - SlidingWindowChunker / SemanticChunker / MultimodalFusionChunker: 各分块器实现
"""
from typing import List

from utils import get_logger, ChunkError
from chunker.models import Chunk
from chunker.sliding_window import SlidingWindowChunker
from chunker.semantic_chunker import SemanticChunker
from chunker.fusion import MultimodalFusionChunker

logger = get_logger(__name__)

__all__ = [
    "Chunk",
    "SlidingWindowChunker",
    "SemanticChunker",
    "MultimodalFusionChunker",
    "get_chunker",
]


def get_chunker(strategy: str = "fusion", **kwargs):
    """根据策略名返回分块器实例

    Args:
        strategy: 分块策略，可选：
            - "sliding_window" / "sliding" / "window": 固定滑动窗口
            - "semantic": 语义分块
            - "fusion" / "multimodal": 图文融合分块（默认）
        **kwargs: 传递给分块器构造函数的参数

    Returns:
        分块器实例

    Raises:
        ChunkError: 未知策略
    """
    strategy = (strategy or "fusion").lower()
    if strategy in ("sliding_window", "sliding", "window"):
        return SlidingWindowChunker(**kwargs)
    if strategy == "semantic":
        return SemanticChunker(**kwargs)
    if strategy in ("fusion", "multimodal"):
        return MultimodalFusionChunker(**kwargs)
    raise ChunkError(
        f"未知分块策略: {strategy}，可选: sliding_window / semantic / fusion"
    )
