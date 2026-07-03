"""评估示例数据集模块

提供 get_sample_dataset() 函数，返回包含 3-5 个示例样本的 EvalDataset，
用于演示与自测。样本覆盖纯文本问题与图文问题两种场景。
"""
from typing import List

from evaluator.dataset import EvalDataset, EvalSample


def get_sample_dataset() -> EvalDataset:
    """构造示例评估数据集

    包含 5 个示例样本：
      - 3 个纯文本问题（机器学习、向量数据库、RAG）
      - 2 个图文问题（含 image 路径，OCR/图像检索场景）

    Returns:
        EvalDataset 实例
    """
    samples: List[EvalSample] = [
        EvalSample(
            question="什么是机器学习？",
            relevant_chunk_ids=["chunk_ml_1", "chunk_ml_2"],
            expected_answer=(
                "机器学习是人工智能的一个分支，通过算法让计算机从数据中"
                "学习规律并做出预测或决策。"
            ),
            image=None,
        ),
        EvalSample(
            question="向量数据库有哪些常见实现？",
            relevant_chunk_ids=["chunk_vecdb_1"],
            expected_answer="常见的向量数据库包括 Chroma、Milvus、Faiss 等。",
            image=None,
        ),
        EvalSample(
            question="RAG 系统的核心流程是什么？",
            relevant_chunk_ids=["chunk_rag_1", "chunk_rag_2", "chunk_rag_3"],
            expected_answer=(
                "RAG 系统的核心流程包括：检索相关文档、构造上下文、"
                "调用 LLM 生成回答。"
            ),
            image=None,
        ),
        EvalSample(
            question="这张图片展示的是什么算法的流程？",
            relevant_chunk_ids=["chunk_img_1", "chunk_img_2"],
            expected_answer="图片展示了 Transformer 模型的注意力机制流程。",
            image="data/sample_transformer.png",
        ),
        EvalSample(
            question="图中的网络结构包含哪些层？",
            relevant_chunk_ids=["chunk_img_3"],
            expected_answer="图中网络结构包含输入层、隐藏层和输出层。",
            image="data/sample_network.png",
        ),
    ]
    return EvalDataset(samples=samples)
