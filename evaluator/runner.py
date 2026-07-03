"""评估运行器模块

提供 EvalRunner 类，对评估数据集执行端到端批量评估：
  1. 调用 QueryRewriter 改写 query（含图片提问场景）
  2. 调用 RetrievalPipeline 检索
  3. 计算检索指标（Recall@k / Precision@k / NDCG@k，k = top_k_rerank）
  4. 调用 LLMGenerator 生成回答
  5. 计算生成指标（faithfulness / answer_completeness / readability）
  6. 汇总所有样本指标，计算平均值
  7. 提供格式化评估报告文本的方法
"""
import os
from typing import Any, Dict, List, Optional

from utils import get_logger, RAGError
from evaluator.dataset import EvalDataset, EvalSample
from evaluator.metrics import (
    recall_at_k,
    precision_at_k,
    ndcg_at_k,
    faithfulness,
    answer_completeness,
    readability,
)

logger = get_logger(__name__)


class EvalRunner:
    """RAG 评估运行器

    对评估数据集执行端到端批量评估，输出每样本指标与汇总平均指标。

    Args:
        top_k_recall: 召回阶段数量（默认 50）
        top_k_rerank: Rerank 后数量（默认 10），检索指标 k 取此值
    """

    def __init__(
        self,
        top_k_recall: int = 50,
        top_k_rerank: int = 10,
    ) -> None:
        self.top_k_recall = top_k_recall
        self.top_k_rerank = top_k_rerank

    # ------------------------------------------------------------------
    # 评估主流程
    # ------------------------------------------------------------------
    def evaluate(
        self,
        dataset: EvalDataset,
        pipeline,
        rewriter,
        generator,
    ) -> Dict[str, Any]:
        """对评估数据集执行端到端批量评估

        Args:
            dataset: 评估数据集
            pipeline: RetrievalPipeline 实例（或兼容对象）
            rewriter: QueryRewriter 实例（或兼容对象）
            generator: LLMGenerator 实例（或兼容对象）

        Returns:
            dict 含：
              - per_sample: 每样本指标列表
              - summary: 平均指标汇总

        Note:
            单样本评估失败不中断整体流程，会在该样本的 error 字段记录异常。
        """
        per_sample_results: List[Dict[str, Any]] = []
        logger.info("开始评估，共 %d 个样本", len(dataset))

        for idx, sample in enumerate(dataset):
            logger.info("评估样本 %d/%d: %s", idx + 1, len(dataset), sample.question[:50])
            result = self._evaluate_sample(sample, pipeline, rewriter, generator)
            per_sample_results.append(result)

        summary = self._aggregate_summary(per_sample_results)
        logger.info("评估完成，%d 个样本，汇总指标: %s", len(per_sample_results), summary)
        return {
            "per_sample": per_sample_results,
            "summary": summary,
        }

    # ------------------------------------------------------------------
    # 单样本评估
    # ------------------------------------------------------------------
    def _evaluate_sample(
        self,
        sample: EvalSample,
        pipeline,
        rewriter,
        generator,
    ) -> Dict[str, Any]:
        """评估单个样本

        流程：改写 → 检索 → 检索指标 → 生成 → 生成指标
        任意阶段失败时记录 error 并返回部分指标（已计算的部分保留）。
        """
        result: Dict[str, Any] = {
            "question": sample.question,
            "relevant_ids": list(sample.relevant_chunk_ids),
            "retrieved_ids": [],
            "retrieval": {},
            "generation": {},
            "error": None,
        }

        try:
            # 1. 改写 query
            text_queries, image_vector = self._rewrite_query(sample, rewriter)
            if not text_queries and not image_vector:
                raise RAGError("改写后查询为空，无法检索")

            # 2. 检索
            candidates = pipeline.retrieve(
                text_queries=text_queries,
                image_vector=image_vector,
                top_k_recall=self.top_k_recall,
                top_k_rerank=self.top_k_rerank,
            )
            retrieved_ids = [c.get("chunk_id") for c in candidates if c.get("chunk_id")]
            result["retrieved_ids"] = retrieved_ids

            # 3. 检索指标（k = top_k_rerank）
            k = self.top_k_rerank
            result["retrieval"] = {
                "recall_at_k": recall_at_k(retrieved_ids, sample.relevant_chunk_ids, k),
                "precision_at_k": precision_at_k(retrieved_ids, sample.relevant_chunk_ids, k),
                "ndcg_at_k": ndcg_at_k(retrieved_ids, sample.relevant_chunk_ids, k),
            }

            # 4. 生成
            gen_result = generator.generate(sample.question, candidates)
            answer = gen_result.get("answer", "") if gen_result else ""
            result["generation"]["answer"] = answer

            # 5. 生成指标
            context = self._build_context(candidates)
            result["generation"]["faithfulness"] = faithfulness(answer, context)
            result["generation"]["answer_completeness"] = answer_completeness(
                answer, sample.question,
            )
            result["generation"]["readability"] = readability(answer)

        except RAGError as e:
            logger.warning("样本评估失败（RAGError）: %s", e)
            result["error"] = str(e)
        except Exception as e:
            logger.warning("样本评估失败（未预期异常）: %s", e, exc_info=True)
            result["error"] = f"未预期异常: {e}"

        return result

    # ------------------------------------------------------------------
    # query 改写（处理纯文本与图文两种场景）
    # ------------------------------------------------------------------
    @staticmethod
    def _rewrite_query(sample: EvalSample, rewriter) -> tuple:
        """改写 query，返回 (text_queries, image_vector)

        含 image 路径时调用 rewrite_with_image，否则调用 rewrite。
        图片文件不存在时降级为纯文本改写。
        """
        if sample.image:
            image_bytes = EvalRunner._load_image(sample.image)
            if image_bytes:
                try:
                    result = rewriter.rewrite_with_image(sample.question, image_bytes)
                    return result.get("text_queries", []), result.get("image_vector")
                except Exception as e:
                    logger.warning(
                        "图片改写失败，降级为纯文本改写: %s", e,
                    )
            else:
                logger.warning("图片加载失败，降级为纯文本改写: %s", sample.image)

        # 纯文本改写
        text_queries = rewriter.rewrite(sample.question)
        if not text_queries:
            text_queries = [sample.question] if sample.question else []
        return text_queries, None

    @staticmethod
    def _load_image(image_path: str) -> Optional[bytes]:
        """加载图片二进制数据，失败返回 None"""
        try:
            if not os.path.exists(image_path):
                logger.warning("图片文件不存在: %s", image_path)
                return None
            with open(image_path, "rb") as f:
                return f.read()
        except OSError as e:
            logger.warning("图片读取失败: %s", e)
            return None

    # ------------------------------------------------------------------
    # 上下文构造
    # ------------------------------------------------------------------
    @staticmethod
    def _build_context(candidates: List[dict]) -> str:
        """拼接候选块文本作为生成指标评估的上下文"""
        if not candidates:
            return ""
        texts = []
        for c in candidates:
            t = c.get("text") if isinstance(c, dict) else None
            if t:
                texts.append(t)
        return "\n".join(texts)

    # ------------------------------------------------------------------
    # 汇总指标
    # ------------------------------------------------------------------
    def _aggregate_summary(self, per_sample_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """计算所有样本指标的平均值

        Args:
            per_sample_results: 每样本评估结果列表

        Returns:
            汇总 dict，含各指标平均值与样本数
        """
        metric_keys = [
            ("retrieval", "recall_at_k"),
            ("retrieval", "precision_at_k"),
            ("retrieval", "ndcg_at_k"),
            ("generation", "faithfulness"),
            ("generation", "answer_completeness"),
            ("generation", "readability"),
        ]

        summary: Dict[str, Any] = {
            "sample_count": len(per_sample_results),
            "error_count": sum(1 for r in per_sample_results if r.get("error")),
        }

        for category, key in metric_keys:
            values = []
            for r in per_sample_results:
                v = r.get(category, {}).get(key)
                if v is not None:
                    values.append(float(v))
            avg = sum(values) / len(values) if values else 0.0
            summary[key] = round(avg, 4)

        return summary

    # ------------------------------------------------------------------
    # 报告格式化
    # ------------------------------------------------------------------
    def format_report(self, result: Dict[str, Any]) -> str:
        """格式化评估结果为可读的文本报告

        Args:
            result: evaluate 方法返回的结果 dict

        Returns:
            多行文本报告
        """
        lines: List[str] = []
        lines.append("=" * 60)
        lines.append("RAG 评估报告")
        lines.append("=" * 60)

        summary = result.get("summary", {})
        lines.append("")
        lines.append("【汇总指标】")
        lines.append(f"  样本总数: {summary.get('sample_count', 0)}")
        lines.append(f"  失败样本数: {summary.get('error_count', 0)}")
        lines.append("")
        lines.append("  检索指标:")
        lines.append(f"    Recall@k        : {summary.get('recall_at_k', 0.0):.4f}")
        lines.append(f"    Precision@k     : {summary.get('precision_at_k', 0.0):.4f}")
        lines.append(f"    NDCG@k          : {summary.get('ndcg_at_k', 0.0):.4f}")
        lines.append("")
        lines.append("  生成指标:")
        lines.append(f"    Faithfulness    : {summary.get('faithfulness', 0.0):.4f}")
        lines.append(f"    Completeness    : {summary.get('answer_completeness', 0.0):.4f}")
        lines.append(f"    Readability     : {summary.get('readability', 0.0):.4f}")

        per_sample = result.get("per_sample", [])
        if per_sample:
            lines.append("")
            lines.append("=" * 60)
            lines.append("【每样本明细】")
            lines.append("=" * 60)
            for i, r in enumerate(per_sample, start=1):
                lines.append("")
                lines.append(f"样本 {i}: {r.get('question', '')}")
                lines.append(f"  相关 chunk_ids: {r.get('relevant_ids', [])}")
                lines.append(f"  检索 chunk_ids: {r.get('retrieved_ids', [])}")
                ret = r.get("retrieval", {})
                lines.append(
                    f"  检索指标 -> Recall@k: {ret.get('recall_at_k', 0.0):.4f}, "
                    f"Precision@k: {ret.get('precision_at_k', 0.0):.4f}, "
                    f"NDCG@k: {ret.get('ndcg_at_k', 0.0):.4f}"
                )
                gen = r.get("generation", {})
                answer = gen.get("answer", "")
                if answer:
                    preview = answer[:80] + ("..." if len(answer) > 80 else "")
                    lines.append(f"  回答预览: {preview}")
                lines.append(
                    f"  生成指标 -> Faithfulness: {gen.get('faithfulness', 0.0):.4f}, "
                    f"Completeness: {gen.get('answer_completeness', 0.0):.4f}, "
                    f"Readability: {gen.get('readability', 0.0):.4f}"
                )
                if r.get("error"):
                    lines.append(f"  ⚠ 错误: {r['error']}")

        lines.append("")
        lines.append("=" * 60)
        return "\n".join(lines)
