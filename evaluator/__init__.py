"""RAG 评估模块

提供检索与生成指标计算、评估数据集管理、端到端批量评估运行器。

主要导出：
  - 检索指标：recall_at_k / precision_at_k / ndcg_at_k / average_precision
  - 生成指标：faithfulness / answer_completeness / readability
  - 数据集：EvalSample / EvalDataset
  - 示例数据：get_sample_dataset
  - 评估运行器：EvalRunner
"""
from evaluator.metrics import (
    recall_at_k,
    precision_at_k,
    ndcg_at_k,
    average_precision,
    faithfulness,
    answer_completeness,
    readability,
)
from evaluator.dataset import EvalSample, EvalDataset
from evaluator.sample_data import get_sample_dataset
from evaluator.runner import EvalRunner

__all__ = [
    # 检索指标
    "recall_at_k",
    "precision_at_k",
    "ndcg_at_k",
    "average_precision",
    # 生成指标
    "faithfulness",
    "answer_completeness",
    "readability",
    # 数据集
    "EvalSample",
    "EvalDataset",
    # 示例数据
    "get_sample_dataset",
    # 评估运行器
    "EvalRunner",
]
