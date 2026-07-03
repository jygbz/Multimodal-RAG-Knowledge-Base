"""双模态向量化模块

提供：
  - TextEmbedder: 文本 Embedding 封装（bge-large-zh-v1.5，维度 1024）
  - ImageEmbedder: 多模态图片 Embedding 封装（CLIP-ViT-L-14，维度 768）
"""
from embedder.text_embedder import TextEmbedder
from embedder.image_embedder import ImageEmbedder

__all__ = ["TextEmbedder", "ImageEmbedder"]
