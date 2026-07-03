"""评估数据集模块

提供：
  - EvalSample：单个评估样本（问题、相关 chunk_id 列表、参考答案、可选图片路径）
  - EvalDataset：评估数据集管理类，支持 JSON 加载/保存、添加样本、迭代

数据集 JSON 格式：
    {
        "samples": [
            {
                "question": "什么是机器学习？",
                "relevant_chunk_ids": ["c1", "c2"],
                "expected_answer": "机器学习是...",        // 可选
                "image": "data/test.png"                  // 可选
            },
            ...
        ]
    }
"""
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterator, List, Optional

from utils import get_logger, RAGError

logger = get_logger(__name__)


@dataclass
class EvalSample:
    """单个评估样本

    Attributes:
        question: 用户问题文本
        relevant_chunk_ids: 标准答案对应的相关 chunk_id 列表
        expected_answer: 参考答案（可选，用于人工对比或未来扩展指标）
        image: 图片路径（可选，用于图文提问场景）
    """
    question: str
    relevant_chunk_ids: List[str] = field(default_factory=list)
    expected_answer: Optional[str] = None
    image: Optional[str] = None

    def to_dict(self) -> dict:
        """转为可序列化的 dict"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "EvalSample":
        """从 dict 构造 EvalSample

        Args:
            data: 含 question / relevant_chunk_ids / expected_answer / image 的 dict

        Returns:
            EvalSample 实例

        Raises:
            RAGError: 缺少必要字段 question
        """
        if not isinstance(data, dict):
            raise RAGError(f"样本数据必须为 dict，实际类型: {type(data)}")
        if "question" not in data or not data["question"]:
            raise RAGError("样本缺少必要字段 question")
        return cls(
            question=data["question"],
            relevant_chunk_ids=list(data.get("relevant_chunk_ids", []) or []),
            expected_answer=data.get("expected_answer"),
            image=data.get("image"),
        )


class EvalDataset:
    """评估数据集管理类

    管理一组 EvalSample，支持 JSON 加载/保存、添加样本、迭代与计数。
    """

    def __init__(self, samples: Optional[List[EvalSample]] = None) -> None:
        self._samples: List[EvalSample] = list(samples) if samples else []

    # ------------------------------------------------------------------
    # 样本管理
    # ------------------------------------------------------------------
    def add_sample(self, sample: EvalSample) -> None:
        """添加一个评估样本

        Args:
            sample: EvalSample 实例

        Raises:
            RAGError: sample 不是 EvalSample 实例
        """
        if not isinstance(sample, EvalSample):
            raise RAGError(f"sample 必须为 EvalSample 实例，实际类型: {type(sample)}")
        self._samples.append(sample)

    @property
    def samples(self) -> List[EvalSample]:
        """获取所有样本（返回副本，避免外部直接修改）"""
        return list(self._samples)

    # ------------------------------------------------------------------
    # 容器协议
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._samples)

    def __iter__(self) -> Iterator[EvalSample]:
        return iter(self._samples)

    def __getitem__(self, index: int) -> EvalSample:
        return self._samples[index]

    # ------------------------------------------------------------------
    # JSON 加载/保存
    # ------------------------------------------------------------------
    @classmethod
    def load_from_json(cls, path: str) -> "EvalDataset":
        """从 JSON 文件加载评估数据集

        JSON 格式见模块文档字符串。

        Args:
            path: JSON 文件路径

        Returns:
            EvalDataset 实例

        Raises:
            RAGError: 文件不存在、JSON 解析失败或格式不合法
        """
        file_path = Path(path)
        if not file_path.exists():
            raise RAGError(f"评估数据集文件不存在: {path}")
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            raise RAGError(f"评估数据集 JSON 解析失败: {e}", cause=e) from e
        except OSError as e:
            raise RAGError(f"评估数据集文件读取失败: {e}", cause=e) from e

        if not isinstance(data, dict):
            raise RAGError(f"评估数据集 JSON 顶层必须为 dict，实际类型: {type(data)}")

        raw_samples = data.get("samples", [])
        if not isinstance(raw_samples, list):
            raise RAGError(f"samples 字段必须为 list，实际类型: {type(raw_samples)}")

        samples: List[EvalSample] = []
        for i, item in enumerate(raw_samples):
            try:
                samples.append(EvalSample.from_dict(item))
            except RAGError as e:
                logger.warning("跳过第 %d 个样本（解析失败）: %s", i, e)

        logger.info("从 %s 加载 %d 个评估样本", path, len(samples))
        return cls(samples=samples)

    def save_to_json(self, path: str) -> None:
        """保存评估数据集到 JSON 文件

        Args:
            path: JSON 文件路径

        Raises:
            RAGError: 文件写入失败
        """
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        data = {"samples": [s.to_dict() for s in self._samples]}
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except OSError as e:
            raise RAGError(f"评估数据集文件写入失败: {e}", cause=e) from e

        logger.info("保存 %d 个评估样本到 %s", len(self._samples), path)
