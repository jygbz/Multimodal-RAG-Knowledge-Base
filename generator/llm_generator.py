"""LLM 生成模块

封装基于检索上下文的 LLM 生成流程：
  - 调用 PromptBuilder 构造约束 Prompt
  - 调用 LLMClient（复用 query/llm_client.py）获取回答
  - 调用 CitationExtractor 生成引用列表
  - 幻觉抑制：上下文为空或全部低分时返回固定话术，禁止编造
"""
from typing import List, Optional

from utils import get_logger, GenerateError, RetrieveError
from query.llm_client import LLMClient
from generator.prompt import PromptBuilder
from generator.citation import CitationExtractor

logger = get_logger(__name__)


# ============================================================
# 常量
# ============================================================
# 低分阈值：候选块分数低于此值视为低质量（与 reranker 默认阈值一致）
LOW_SCORE_THRESHOLD = 0.1

# 无相关资料时的固定话术
NO_CONTEXT_ANSWER = "无相关资料：当前检索上下文不足以回答该问题。"


class LLMGenerator:
    """LLM 生成器

    使用 LLMClient 调用 LLM，基于检索上下文生成带溯源的回答。
    内置幻觉抑制策略：上下文不足时直接返回固定话术，不调用 LLM。

    Args:
        llm_client: 可选的 LLMClient 实例，未提供时按需懒加载创建
        prompt_builder: 可选的 PromptBuilder 实例
        citation_extractor: 可选的 CitationExtractor 实例
        low_score_threshold: 低分阈值，候选块分数低于此值视为低质量
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        prompt_builder: Optional[PromptBuilder] = None,
        citation_extractor: Optional[CitationExtractor] = None,
        low_score_threshold: float = LOW_SCORE_THRESHOLD,
    ) -> None:
        self._llm_client = llm_client
        self._prompt_builder = prompt_builder or PromptBuilder()
        self._citation_extractor = citation_extractor or CitationExtractor()
        self.low_score_threshold = low_score_threshold

    # ------------------------------------------------------------------
    # LLM 客户端懒加载
    # ------------------------------------------------------------------
    def _get_llm_client(self) -> Optional[LLMClient]:
        """懒加载获取 LLMClient 实例

        初始化失败时返回 None，由调用方判断 is_available。
        """
        if self._llm_client is not None:
            return self._llm_client
        try:
            self._llm_client = LLMClient()
        except Exception as e:
            logger.warning("LLMClient 初始化失败: %s", e)
            self._llm_client = None
        return self._llm_client

    # ------------------------------------------------------------------
    # 生成主流程
    # ------------------------------------------------------------------
    def generate(self, question: str, candidates: List[dict]) -> dict:
        """基于检索上下文生成回答

        流程：
          1. 幻觉抑制：candidates 为空或全部低分时调用 generate_no_context
          2. 检查 LLM 可用性，不可用时抛 GenerateError
          3. 构造约束 Prompt，调用 LLMClient.chat
          4. 提取引用列表，返回结果

        Args:
            question: 用户问题
            candidates: 检索候选块列表

        Returns:
            dict 含：
              - answer: 回答正文
              - citations: 引用列表（每项含 index、source、page_num、image_index、chunk_id）
              - raw_response: LLM 原始回复

        Raises:
            GenerateError: LLM 不可用或调用失败
        """
        # 幻觉抑制：上下文不足时直接返回固定话术
        if self._is_context_insufficient(candidates):
            logger.info("检索上下文不足（空或全部低分），返回无相关资料话术")
            return self.generate_no_context(question)

        # 获取 LLM 客户端并检查可用性
        llm = self._get_llm_client()
        if llm is None or not getattr(llm, "is_available", False):
            logger.error("LLM 客户端不可用，无法生成回答")
            raise GenerateError("LLM 客户端不可用，无法生成回答")

        # 构造约束 Prompt
        messages = self._prompt_builder.build(question, candidates)

        # 调用 LLM
        try:
            raw_response = llm.chat(messages)
        except RetrieveError as e:
            logger.error("LLM 调用失败: %s", e)
            raise GenerateError(f"LLM 调用失败: {e}", cause=e) from e
        except Exception as e:
            logger.error("LLM 调用异常: %s", e)
            raise GenerateError(f"LLM 调用异常: {e}", cause=e) from e

        # LLM 返回空内容时回退到固定话术
        if not raw_response or not raw_response.strip():
            logger.warning("LLM 返回空内容，回退到无相关资料话术")
            raw_response = NO_CONTEXT_ANSWER

        # 提取引用列表
        citations = self._citation_extractor.extract(candidates, raw_response)

        logger.info("生成完成，引用数=%d", len(citations))
        return {
            "answer": raw_response,
            "citations": citations,
            "raw_response": raw_response,
        }

    def generate_no_context(self, question: str) -> dict:
        """上下文不足时的生成（返回固定话术，不调用 LLM）

        Args:
            question: 用户问题

        Returns:
            dict 含 answer（固定话术）、citations（空列表）、raw_response
        """
        logger.info("上下文不足，返回固定话术")
        return {
            "answer": NO_CONTEXT_ANSWER,
            "citations": [],
            "raw_response": NO_CONTEXT_ANSWER,
        }

    # ------------------------------------------------------------------
    # 幻觉抑制辅助
    # ------------------------------------------------------------------
    def _is_context_insufficient(self, candidates: List[dict]) -> bool:
        """判断检索上下文是否不足

        上下文不足的条件：
          - candidates 为空
          - 所有候选块分数均低于阈值（视为全部低质量）

        Args:
            candidates: 检索候选块列表

        Returns:
            True 表示上下文不足
        """
        if not candidates:
            return True
        # 至少有一个候选块分数达到阈值才视为上下文充足
        has_valid = any(
            self._get_score(c) >= self.low_score_threshold for c in candidates
        )
        return not has_valid

    @staticmethod
    def _get_score(candidate: dict) -> float:
        """安全获取候选块分数，异常时返回 0.0"""
        try:
            return float(candidate.get("score", 0.0))
        except (TypeError, ValueError):
            return 0.0
