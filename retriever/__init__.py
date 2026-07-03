"""多路混合检索 + Rerank 模块

提供：
  - BM25Channel: BM25 关键词检索通道
  - TextVectorChannel: 文本向量检索通道
  - ImageVectorChannel: 多模态图像向量检索通道
  - ResultMerger: 三路结果合并去重
  - Reranker: Rerank 重排（bge-reranker-v2-large）
  - RetrievalPipeline: 检索流水线编排
  - get_retrieval_pipeline: 工厂函数
"""
from retriever.channels import BM25Channel, TextVectorChannel, ImageVectorChannel
from retriever.merger import ResultMerger
from retriever.reranker import Reranker
from retriever.pipeline import RetrievalPipeline

__all__ = [
    "BM25Channel",
    "TextVectorChannel",
    "ImageVectorChannel",
    "ResultMerger",
    "Reranker",
    "RetrievalPipeline",
    "get_retrieval_pipeline",
]


def get_retrieval_pipeline() -> RetrievalPipeline:
    """获取检索流水线实例（使用默认配置与默认依赖）

    使用工厂函数 get_vector_store / get_keyword_store / TextEmbedder
    构造各通道依赖。各依赖均为懒加载，此处仅创建实例不触发模型加载。

    Returns:
        RetrievalPipeline 实例
    """
    from storage.vector_store import get_vector_store
    from storage.keyword_store import get_keyword_store
    from embedder.text_embedder import TextEmbedder

    vector_store = get_vector_store()
    keyword_store = get_keyword_store()
    text_embedder = TextEmbedder()

    bm25_channel = BM25Channel(keyword_store=keyword_store)
    text_vector_channel = TextVectorChannel(
        text_embedder=text_embedder, vector_store=vector_store,
    )
    image_vector_channel = ImageVectorChannel(vector_store=vector_store)
    merger = ResultMerger()
    reranker = Reranker()

    return RetrievalPipeline(
        bm25_channel=bm25_channel,
        text_vector_channel=text_vector_channel,
        image_vector_channel=image_vector_channel,
        merger=merger,
        reranker=reranker,
    )
