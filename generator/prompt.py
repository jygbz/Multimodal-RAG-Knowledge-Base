"""约束 Prompt 构造模块

构造 RAG 生成所需的约束 Prompt（OpenAI messages 格式）：
  - system message：限定仅使用检索上下文、禁用模型内部知识、要求标注来源、禁止编造
  - user message：拼接问题 + 编号后的上下文片段（每个片段标注 [编号]《文件名》第X页 图表Y）
  - build_no_context：上下文不足时引导回答"无相关资料"的 Prompt
"""
import os
from typing import List

from utils import get_logger

logger = get_logger(__name__)


# ============================================================
# Prompt 模板常量（集中管理，便于维护）
# ============================================================
SYSTEM_PROMPT = """你是一个严格基于检索上下文回答问题的助手。请遵守以下约束：
1. 仅使用下方提供的检索上下文回答问题，禁止使用模型内部知识或外部信息。
2. 回答时必须在对应内容后标注来源，格式为：[编号]《文件名》第X页 图表Y（若无图片则省略图表编号）。
3. 若检索上下文不足以回答问题，必须直接说明"无相关资料"，禁止编造或猜测。
4. 保持回答简洁、准确，不要添加上下文中未出现的信息。"""

NO_CONTEXT_SYSTEM_PROMPT = """你是一个严格基于检索上下文回答问题的助手。
当前没有可用的检索上下文。请直接告知用户"无相关资料"，不要尝试回答问题，禁止编造任何内容。"""

USER_PROMPT_TEMPLATE = """问题：{question}

检索上下文：
{context}

请基于以上上下文回答问题，并在相关内容后标注来源编号。若上下文不足，请直接说明"无相关资料"。"""

NO_CONTEXT_USER_TEMPLATE = """问题：{question}

当前没有可用的检索上下文。请直接说明"无相关资料"。"""


class PromptBuilder:
    """约束 Prompt 构造器

    构造 OpenAI 格式的 messages 列表，包含严格的上下文约束与溯源要求。
    """

    def build(self, question: str, candidates: List[dict]) -> List[dict]:
        """构造带检索上下文的约束 Prompt

        Args:
            question: 用户问题
            candidates: 检索候选块列表，每项含 chunk_id、text、source、
                page_num、image_index 等字段

        Returns:
            OpenAI 格式 messages 列表（system + user）
        """
        # 拼接编号后的上下文片段
        context_parts = []
        for idx, cand in enumerate(candidates, start=1):
            text = cand.get("text", "")
            source = self._format_source(cand.get("source"))
            page_num = cand.get("page_num")
            image_index = cand.get("image_index")
            # 构造片段标注：[编号]《文件名》第X页 图表Y
            label = f"[{idx}]《{source}》第{page_num}页"
            if image_index is not None:
                label += f" 图表{image_index}"
            context_parts.append(f"{label}\n{text}")

        context = "\n\n".join(context_parts) if context_parts else "（无上下文）"

        user_content = USER_PROMPT_TEMPLATE.format(
            question=question, context=context,
        )

        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    def build_no_context(self, question: str) -> List[dict]:
        """构造上下文不足时的 Prompt（引导回答"无相关资料"）

        Args:
            question: 用户问题

        Returns:
            OpenAI 格式 messages 列表（system + user）
        """
        user_content = NO_CONTEXT_USER_TEMPLATE.format(question=question)
        return [
            {"role": "system", "content": NO_CONTEXT_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    # ------------------------------------------------------------------
    # 辅助方法
    # ------------------------------------------------------------------
    @staticmethod
    def _format_source(source) -> str:
        """从 source 字段提取文件名

        source 格式为 "文件名|绝对路径"（由 parser.base.make_source 生成），
        提取文件名部分；若无 "|" 则尝试取 basename；空值返回"未知文件"。
        """
        if not source:
            return "未知文件"
        if "|" in source:
            return source.split("|", 1)[0]
        # 无分隔符时尝试取 basename
        return os.path.basename(source)
